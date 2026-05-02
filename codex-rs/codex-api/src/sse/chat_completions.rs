//! Chat Completions SSE stream parser that translates OpenAI Chat Completions
//! streaming events into Codex's internal `ResponseEvent` format.

use crate::common::ResponseEvent;
use crate::common::ResponseStream;
use crate::error::ApiError;
use crate::rate_limits::parse_all_rate_limits;
use crate::telemetry::SseTelemetry;
use codex_client::ByteStream;
use codex_client::StreamResponse;
use codex_protocol::models::ResponseItem;
use serde::Deserialize;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Duration;
use tokio::sync::mpsc;
use tracing::instrument;

const OPENAI_MODEL_HEADER: &str = "openai-model";

/// Spawns a background task that reads Chat Completions SSE chunks from
/// `stream_response` and emits `ResponseEvent`s on the returned stream.
#[instrument(
    name = "chat_completions.spawn_response_stream",
    level = "info",
    skip_all
)]
pub fn spawn_chat_completions_stream(
    stream_response: StreamResponse,
    idle_timeout: Duration,
    telemetry: Option<Arc<dyn SseTelemetry>>,
    turn_state: Option<Arc<OnceLock<String>>>,
) -> ResponseStream {
    let rate_limit_snapshots = parse_all_rate_limits(&stream_response.headers);
    let server_model = stream_response
        .headers
        .get(OPENAI_MODEL_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string);
    if let Some(turn_state) = turn_state.as_ref()
        && let Some(header_value) = stream_response
            .headers
            .get("x-codex-turn-state")
            .and_then(|v| v.to_str().ok())
    {
        let _ = turn_state.set(header_value.to_string());
    }

    let (tx_event, rx_event) = mpsc::channel::<Result<ResponseEvent, ApiError>>(1600);

    tokio::spawn(async move {
        if let Some(model) = server_model {
            let _ = tx_event.send(Ok(ResponseEvent::ServerModel(model))).await;
        }
        for snapshot in rate_limit_snapshots {
            let _ = tx_event.send(Ok(ResponseEvent::RateLimits(snapshot))).await;
        }
        process_chat_completions_sse(
            stream_response.bytes,
            tx_event,
            idle_timeout,
            telemetry,
        )
        .await;
    });

    ResponseStream { rx_event, upstream_request_id: None }
}

/// A single streaming chunk from the Chat Completions API.
#[derive(Debug, Deserialize)]
struct ChatCompletionChunk {
    id: Option<String>,
    model: Option<String>,
    choices: Option<Vec<ChatCompletionChoice>>,
    usage: Option<ChatCompletionUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionChoice {
    index: Option<i64>,
    delta: Option<ChatCompletionDelta>,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionDelta {
    role: Option<String>,
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ChatCompletionToolCall>>,
    reasoning_content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionToolCall {
    index: Option<i64>,
    id: Option<String>,
    r#type: Option<String>,
    function: Option<ChatCompletionFunction>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionFunction {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionUsage {
    prompt_tokens: Option<i64>,
    completion_tokens: Option<i64>,
    total_tokens: Option<i64>,
    prompt_tokens_details: Option<ChatCompletionPromptTokensDetails>,
    completion_tokens_details: Option<ChatCompletionCompletionTokensDetails>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionPromptTokensDetails {
    cached_tokens: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionCompletionTokensDetails {
    reasoning_tokens: Option<i64>,
}

/// Mutable state tracking the ongoing tool call assembly across chunks.
struct ToolCallAccumulator {
    id: String,
    name: String,
    arguments: String,
}

/// Processes the Chat Completions SSE byte stream and emits ResponseEvents.
async fn process_chat_completions_sse(
    stream: ByteStream,
    tx_event: mpsc::Sender<Result<ResponseEvent, ApiError>>,
    idle_timeout: Duration,
    _telemetry: Option<Arc<dyn SseTelemetry>>,
) {
    use eventsource_stream::Eventsource;
    use futures::StreamExt;
    use tokio::time::timeout;

    let mut source = stream.eventsource();

    // Track whether we've emitted initial events for this response.
    let mut response_emitted = false;
    let mut message_item_emitted = false;
    let mut response_id = String::new();

    // Accumulate tool calls across chunks.
    let mut pending_tool_calls: Vec<ToolCallAccumulator> = Vec::new();

    // Accumulate assistant text for the final OutputItemDone message.
    let mut accumulated_text = String::new();

    loop {
        let event = match timeout(idle_timeout, source.next()).await {
            Ok(None) => break,
            Ok(Some(Err(e))) => {
                let _ = tx_event
                    .send(Err(ApiError::Stream(format!(
                        "Chat Completions SSE error: {e}"
                    ))))
                    .await;
                break;
            }
            Ok(Some(Ok(event))) => event,
            Err(_) => {
                let _ = tx_event
                    .send(Err(ApiError::Stream(
                        "Chat Completions stream idle timeout".into(),
                    )))
                    .await;
                break;
            }
        };

        let data = event.data.trim().to_string();

        // End of stream.
        if data == "[DONE]" {
            // Emit completed event with usage if available.
            let _ = tx_event
                .send(Ok(ResponseEvent::Completed {
                    response_id: response_id.clone(),
                    token_usage: None,
                    end_turn: None,
                }))
                .await;
            break;
        }

        let chunk: ChatCompletionChunk = match serde_json::from_str(&data) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!("Failed to parse Chat Completions chunk: {e}\nData: {data}");
                continue;
            }
        };

        if let Some(id) = &chunk.id {
            if response_id.is_empty() {
                response_id = id.clone();
            }
        }

        // Emit response.created on first chunk.
        if !response_emitted {
            let _ = tx_event.send(Ok(ResponseEvent::Created)).await;
            response_emitted = true;
        }

        let choices = match chunk.choices {
            Some(c) => c,
            None => continue,
        };

        for choice in choices {
            let delta = match &choice.delta {
                Some(d) => d,
                None => continue,
            };

            // Emit output_item.added for assistant message on first content.
            if !message_item_emitted {
                if delta.role.as_deref() == Some("assistant")
                    || delta.content.is_some()
                    || delta.tool_calls.is_some()
                {
                    let _ = tx_event
                        .send(Ok(ResponseEvent::OutputItemAdded(ResponseItem::Message {
                            id: None,
                            role: "assistant".into(),
                            content: vec![],
                            phase: None,
                        })))
                        .await;
                    message_item_emitted = true;
                }
            }

            // Handle reasoning content (thinking mode).
            if let Some(reasoning) = &delta.reasoning_content {
                let _ = tx_event
                    .send(Ok(ResponseEvent::ReasoningContentDelta {
                        delta: reasoning.clone(),
                        content_index: 0,
                    }))
                    .await;
            }

            // Handle text content delta.
            if let Some(content) = &delta.content {
                accumulated_text.push_str(content);
                let _ = tx_event
                    .send(Ok(ResponseEvent::OutputTextDelta(content.clone())))
                    .await;
            }

            // Handle tool calls.
            if let Some(tool_calls) = &delta.tool_calls {
                for tc in tool_calls {
                    let idx = tc.index.unwrap_or(0) as usize;

                    // Ensure accumulator exists.
                    if idx >= pending_tool_calls.len() {
                        pending_tool_calls.push(ToolCallAccumulator {
                            id: String::new(),
                            name: String::new(),
                            arguments: String::new(),
                        });
                    }

                    let acc = &mut pending_tool_calls[idx];

                    // First chunk for this tool call contains id and name.
                    if let Some(id) = &tc.id {
                        acc.id = id.clone();
                    }
                    if let Some(func) = &tc.function {
                        if let Some(name) = &func.name {
                            acc.name = name.clone();
                        }
                        if let Some(args) = &func.arguments {
                            acc.arguments.push_str(args);
                        }
                    }
                }
            }

            // Handle finish_reason.
            if let Some(reason) = &choice.finish_reason {
                // Flush any pending tool calls as completed items.
                for acc in pending_tool_calls.drain(..) {
                    let call_id = if acc.id.is_empty() {
                        format!("call_{:x}", std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_nanos())
                    } else {
                        acc.id.clone()
                    };
                    let function_call = ResponseItem::FunctionCall {
                        id: None,
                        name: acc.name.clone(),
                        namespace: None,
                        arguments: acc.arguments.clone(),
                        call_id,
                    };
                    let _ = tx_event
                        .send(Ok(ResponseEvent::OutputItemAdded(function_call.clone())))
                        .await;
                    let _ = tx_event
                        .send(Ok(ResponseEvent::OutputItemDone(function_call)))
                        .await;
                }

                if reason == "stop" || reason == "end_turn" {
                    // Finalize the assistant message item with accumulated text.
                    if message_item_emitted {
                        let message_content = if accumulated_text.is_empty() {
                            vec![]
                        } else {
                            vec![codex_protocol::models::ContentItem::OutputText {
                                text: std::mem::take(&mut accumulated_text),
                            }]
                        };
                        let _ = tx_event
                            .send(Ok(ResponseEvent::OutputItemDone(
                                ResponseItem::Message {
                                    id: None,
                                    role: "assistant".into(),
                                    content: message_content,
                                    phase: None,
                                },
                            )))
                            .await;
                    }
                    let _ = tx_event
                        .send(Ok(ResponseEvent::Completed {
                            response_id: response_id.clone(),
                            token_usage: None,
                            end_turn: None,
                        }))
                        .await;
                } else if reason == "tool_calls" {
                    // Tool calls already flushed above; response continues.
                }
            }
        }
    }
}
