//! Chat Completions API endpoint client.
//!
//! Translates Codex's internal `ResponsesApiRequest` format into the OpenAI
//! Chat Completions wire format, and pipes the streaming response through
//! the Chat Completions SSE parser back into `ResponseEvent`s.

use crate::auth::SharedAuthProvider;
use crate::common::ResponseStream;
use crate::common::ResponsesApiRequest;
use crate::endpoint::session::EndpointSession;
use crate::error::ApiError;
use crate::provider::Provider;
use crate::requests::Compression;
use crate::sse::chat_completions::spawn_chat_completions_stream;
use crate::telemetry::SseTelemetry;
use codex_client::HttpTransport;
use codex_client::RequestCompression;
use codex_client::RequestTelemetry;
use codex_protocol::models::ContentItem;
use codex_protocol::models::ResponseItem;
use http::HeaderMap;
use http::HeaderValue;
use http::Method;
use serde_json::json;
use serde_json::Value;
use std::sync::Arc;
use std::sync::OnceLock;
use tracing::instrument;

pub struct ChatCompletionsClient<T: HttpTransport> {
    session: EndpointSession<T>,
    sse_telemetry: Option<Arc<dyn SseTelemetry>>,
}

impl<T: HttpTransport> ChatCompletionsClient<T> {
    pub fn new(transport: T, provider: Provider, auth: SharedAuthProvider) -> Self {
        Self {
            session: EndpointSession::new(transport, provider, auth),
            sse_telemetry: None,
        }
    }

    pub fn with_telemetry(
        self,
        request: Option<Arc<dyn RequestTelemetry>>,
        sse: Option<Arc<dyn SseTelemetry>>,
    ) -> Self {
        Self {
            session: self.session.with_request_telemetry(request),
            sse_telemetry: sse,
        }
    }

    fn path() -> &'static str {
        "chat/completions"
    }

    /// Stream a request using the Chat Completions wire protocol.
    ///
    /// The `ResponsesApiRequest` is translated to Chat Completions format,
    /// sent to the provider, and the streaming response is translated back
    /// into `ResponseEvent`s.
    #[instrument(
        name = "chat_completions.stream_request",
        level = "info",
        skip_all,
        fields(
            transport = "chat_completions_http",
            http.method = "POST",
            api.path = "chat/completions"
        )
    )]
    pub async fn stream_request(
        &self,
        request: ResponsesApiRequest,
        extra_headers: HeaderMap,
        compression: Compression,
        turn_state: Option<Arc<OnceLock<String>>>,
    ) -> Result<ResponseStream, ApiError> {
        let body = translate_request(&request)?;

        let request_compression = match compression {
            Compression::None => RequestCompression::None,
            Compression::Zstd => RequestCompression::Zstd,
        };

        let stream_response = self
            .session
            .stream_with(
                Method::POST,
                Self::path(),
                extra_headers,
                Some(body),
                |req| {
                    req.headers.insert(
                        http::header::ACCEPT,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    req.compression = request_compression;
                },
            )
            .await?;

        Ok(spawn_chat_completions_stream(
            stream_response,
            self.session.provider().stream_idle_timeout,
            self.sse_telemetry.clone(),
            turn_state,
        ))
    }
}

/// Translates a `ResponsesApiRequest` into a Chat Completions request body.
fn translate_request(req: &ResponsesApiRequest) -> Result<Value, ApiError> {
    let mut messages: Vec<Value> = Vec::new();

    // System message from instructions.
    if !req.instructions.is_empty() {
        messages.push(json!({
            "role": "system",
            "content": req.instructions
        }));
    }

    // Track pending reasoning text to attach to the next assistant message.
    let mut pending_reasoning: Option<String> = None;

    // Translate input items to messages.
    for item in &req.input {
        match item {
            ResponseItem::Reasoning { content, .. } => {
                let text = content
                    .as_ref()
                    .map(|items| {
                        items
                            .iter()
                            .map(|c| match c {
                                codex_protocol::models::ReasoningItemContent::ReasoningText {
                                    text,
                                } => text.as_str(),
                                codex_protocol::models::ReasoningItemContent::Text { text } => {
                                    text.as_str()
                                }
                            })
                            .collect::<Vec<_>>()
                            .join("")
                    })
                    .unwrap_or_default();
                if !text.is_empty() {
                    pending_reasoning = Some(text);
                }
            }
            ResponseItem::Message { role, content, .. } => {
                let text = content
                    .iter()
                    .map(|c| match c {
                        ContentItem::InputText { text } => text.as_str(),
                        ContentItem::OutputText { text } => text.as_str(),
                        _ => "",
                    })
                    .collect::<Vec<_>>()
                    .join("");
                let chat_role = match role.as_str() {
                    "developer" => "system",
                    other => other,
                };
                // For assistant messages, include reasoning_content if pending.
                let mut msg = if text.is_empty() {
                    json!({ "role": chat_role, "content": "" })
                } else {
                    json!({ "role": chat_role, "content": text })
                };
                if chat_role == "assistant" {
                    if let Some(reasoning) = pending_reasoning.take() {
                        msg.as_object_mut()
                            .unwrap()
                            .insert("reasoning_content".into(), json!(reasoning));
                    }
                }
                if chat_role == "system" {
                    // Merge consecutive system messages.
                    if let Some(last) = messages.last_mut() {
                        if last.get("role").and_then(|v| v.as_str()) == Some("system") {
                            let existing = last["content"].as_str().unwrap_or("").to_string();
                            last["content"] = json!(format!("{existing}\n\n{text}"));
                            continue;
                        }
                    }
                }
                if !text.is_empty() || msg.get("reasoning_content").is_some() {
                    messages.push(msg);
                }
            }
            ResponseItem::FunctionCall {
                name,
                arguments,
                call_id,
                ..
            } => {
                // Flush any pending reasoning into a standalone assistant message first.
                if let Some(reasoning) = pending_reasoning.take() {
                    messages.push(json!({
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": reasoning
                    }));
                }
                // Merge consecutive FunctionCalls into a single assistant message
                // with a tool_calls array, as required by the Chat Completions API.
                let tc = json!({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments
                    }
                });
                if let Some(last) = messages.last_mut() {
                    if last.get("role").and_then(|v| v.as_str()) == Some("assistant")
                        && last.get("tool_calls").is_some()
                    {
                        last["tool_calls"].as_array_mut().unwrap().push(tc);
                        continue;
                    }
                }
                messages.push(json!({
                    "role": "assistant",
                    "tool_calls": [tc]
                }));
            }
            ResponseItem::FunctionCallOutput { call_id, output } => {
                let content = match &output.body {
                    codex_protocol::models::FunctionCallOutputBody::Text(t) => t.clone(),
                    codex_protocol::models::FunctionCallOutputBody::ContentItems(items) => items
                        .iter()
                        .map(|i| match i {
                            codex_protocol::models::FunctionCallOutputContentItem::InputText {
                                text,
                            } => text.as_str(),
                            _ => "",
                        })
                        .collect::<Vec<_>>()
                        .join(""),
                };
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content
                }));
            }
            _ => {
                // Skip items that don't translate to Chat Completions messages
                // (e.g., LocalShellCall, etc.)
            }
        }
    }

    let mut body = json!({
        "model": req.model,
        "messages": messages,
        "stream": true,
    });

    // Add tools if present.
    // Chat Completions requires tools in the format:
    //   {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
    // whereas Responses API uses the flat format:
    //   {"type": "function", "name": "...", "description": "...", "parameters": {...}}
    if !req.tools.is_empty() {
        let chat_tools: Vec<Value> = req
            .tools
            .iter()
            .filter_map(|tool| {
                // Only translate function-type tools; skip local_shell, web_search, etc.
                let tool_type = tool.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if tool_type != "function" {
                    return None;
                }
                let mut func_obj = serde_json::Map::new();
                if let Some(name) = tool.get("name") {
                    func_obj.insert("name".into(), name.clone());
                }
                if let Some(desc) = tool.get("description") {
                    func_obj.insert("description".into(), desc.clone());
                }
                if let Some(params) = tool.get("parameters") {
                    func_obj.insert("parameters".into(), params.clone());
                }
                Some(json!({
                    "type": "function",
                    "function": func_obj,
                }))
            })
            .collect();

        if !chat_tools.is_empty() {
            body["tools"] = json!(chat_tools);
            body["tool_choice"] = json!(req.tool_choice);
            body["parallel_tool_calls"] = json!(req.parallel_tool_calls);
        }
    }

    // Pass reasoning effort through if present.
    if let Some(reasoning) = &req.reasoning {
        if let Some(effort) = &reasoning.effort {
            body["reasoning_effort"] = json!(format!("{effort:?}").to_lowercase());
        }
    }

    Ok(body)
}
