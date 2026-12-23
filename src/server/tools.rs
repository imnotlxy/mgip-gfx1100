//! Single function-call turns: constrained recipient routing and argument parsing.

use crate::model::Model;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;

pub struct Tools {
    pub definitions: Vec<Value>,
    pub choice: Value,
    forced: Option<String>,
}

pub enum Reply {
    Text(String),
    Call { name: String, arguments: String },
}

fn name(v: &Value) -> Result<&str> {
    let n = v.as_str().context("expected a function name")?;
    ensure!(
        (1..=64).contains(&n.len())
            && n.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            && !matches!(n, "user" | "self" | "commentary"),
        "invalid function name"
    );
    Ok(n)
}

impl Tools {
    pub fn parse(v: &Value) -> Result<Self> {
        let definitions = match &v["tools"] {
            Value::Null => vec![],
            Value::Array(a) => a.clone(),
            _ => bail!("tools must be an array"),
        };
        let mut names = vec![];
        for f in &definitions {
            ensure!(f["type"] == "function", "only function tools are supported");
            let n = name(&f["name"])?;
            ensure!(!names.contains(&n), "duplicate function name");
            names.push(n);
        }

        let choice = if v["tool_choice"].is_null() {
            json!(if names.is_empty() { "none" } else { "auto" })
        } else {
            v["tool_choice"].clone()
        };
        let forced = if choice == "none" || choice == "auto" {
            None
        } else if choice == "required" {
            ensure!(!names.is_empty(), "no function available");
            (names.len() == 1).then(|| names[0].to_owned())
        } else if choice["type"] == "function" {
            let n = name(&choice["name"])?;
            ensure!(names.contains(&n), "unknown tool_choice");
            Some(n.to_owned())
        } else {
            bail!("unsupported tool_choice")
        };

        Ok(Self {
            definitions,
            choice,
            forced,
        })
    }

    pub fn enabled(&self) -> bool {
        !self.definitions.is_empty() && self.choice != "none"
    }

    pub fn system(&self) -> String {
        if !self.enabled() {
            return String::new();
        }
        let schema = serde_json::to_string(&self.definitions)
            .unwrap()
            .replace("<|", "< |");
        let rule = if self.choice == "auto" {
            "If no function is needed, respond to user normally."
        } else {
            "You must call one of the listed functions."
        };
        let mut names = self
            .definitions
            .iter()
            .map(|f| f["name"].clone())
            .collect::<Vec<_>>();
        if self.choice == "auto" {
            names.push(json!("user"));
        }
        format!(
            "\n\nAvailable functions: {schema}\nCall at most one function by addressing your message to that function name. The function message must be a JSON object containing only its arguments. Do not include Markdown. {rule}\n# Valid recipients: {}.",
            json!(names)
        )
    }

    pub fn header(&self) -> String {
        if !self.enabled() {
            return "<|start|>assistant to=user<|message|>".into();
        }
        if let Some(n) = &self.forced {
            format!("<|start|>assistant to={n}<|message|>{{")
        } else {
            "<|start|>assistant to=".into()
        }
    }

    /// Greedily constrain recipient generation to the advertised tool names (plus `user`
    /// when `tool_choice` is `auto`), evaluating shared BPE prefixes only once.
    pub fn route(
        &self,
        model: &mut Model,
        tok: &tokenizers::Tokenizer,
        pos: &mut usize,
        first: &mut u32,
        row: &mut usize,
    ) -> Result<String> {
        if !self.enabled() || self.forced.is_some() {
            return Ok(String::new());
        }

        let mut options = Vec::new();
        let mut add = |n: &str| -> Result<()> {
            let suffix = if n == "user" {
                format!("{n}<|message|>")
            } else {
                format!("{n}<|message|>{{")
            };
            let tokens = tok
                .encode(suffix.as_str(), false)
                .map_err(anyhow::Error::from_boxed)?
                .get_ids()
                .to_vec();
            options.push((suffix, tokens));
            Ok(())
        };
        for f in &self.definitions {
            add(name(&f["name"])?)?;
        }
        if self.choice == "auto" {
            add("user")?;
        }

        let mut logits = Vec::new();
        let mut i = 0;
        while options.len() > 1 {
            model.logits(*row, &mut logits);
            let selected = options
                .iter()
                .map(|(_, ids)| ids.get(i).copied().context("ambiguous function names"))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .max_by(|&a, &b| logits[a as usize].total_cmp(&logits[b as usize]))
                .unwrap();
            options.retain(|(_, ids)| ids[i] == selected);
            if options.len() > 1 {
                model.block(&[selected], *pos, true)?;
                *pos += 1;
                i += 1;
                *row = 0;
            }
        }

        let (suffix, tokens) = options.pop().context("missing function recipient")?;
        for chunk in tokens[i..].chunks(16) {
            *row = chunk.len() - 1;
            *first = model.block(chunk, *pos, true)?[*row];
            *pos += chunk.len();
        }
        Ok(suffix)
    }

    pub fn finish(&self, text: &str, complete: bool) -> Result<Reply> {
        let (recipient, body) = if let Some(n) = &self.forced {
            (n.as_str(), format!("{{{text}"))
        } else {
            let (r, s) = text
                .split_once("<|message|>")
                .context("missing recipient delimiter")?;
            (r.trim(), s.to_owned())
        };
        if recipient == "user" && self.choice == "auto" {
            return Ok(Reply::Text(body));
        }

        let f = self
            .definitions
            .iter()
            .find(|f| f["name"] == recipient)
            .context("unexpected function recipient")?;
        let arguments = if complete {
            let args = if body.trim_start().starts_with("<atem:function_calls>") {
                parse_atem(&body, f)?
            } else {
                serde_json::from_str::<Value>(body.trim()).context("invalid function arguments")?
            };
            ensure!(args.is_object(), "expected JSON arguments");
            args.to_string()
        } else {
            body
        };

        Ok(Reply::Call {
            name: recipient.into(),
            arguments,
        })
    }
}

/// Fallback parser for models emitting native ATEM XML parameter blocks instead of JSON.
fn parse_atem(body: &str, f: &Value) -> Result<Value> {
    let prefix = format!("<atem:invoke name=\"{}\">", name(&f["name"])?);
    let (_, rest) = body.split_once(&prefix).context("invalid invocation")?;
    let (mut rest, _) = rest
        .split_once("</atem:invoke>")
        .context("unterminated invocation")?;

    let mut obj = json!({});
    while !rest.trim().is_empty() {
        let (key, s) = rest
            .trim_start()
            .strip_prefix("<atem:parameter name=\"")
            .and_then(|s| s.split_once("\">"))
            .context("invalid parameter")?;
        let (value, tail) = s
            .split_once("</atem:parameter>")
            .context("unterminated parameter")?;
        ensure!(obj.get(key).is_none(), "duplicate parameter");
        obj[key] = if f["parameters"]["properties"][key]["type"] == "string" {
            Value::String(value.to_owned())
        } else {
            serde_json::from_str(value).unwrap_or_else(|_| json!(value))
        };
        rest = tail;
    }
    Ok(obj)
}

pub fn history(item: &Value, calls: &mut HashMap<String, String>) -> Result<Option<String>> {
    match item["type"].as_str() {
        Some("function_call") => {
            let n = name(&item["name"])?;
            let id = item["call_id"].as_str().context("call_id is required")?;
            calls.insert(id.into(), n.into());
            let args = item["arguments"]
                .as_str()
                .context("expected arguments string")?
                .replace("<|", "< |");
            Ok(Some(format!(
                "<|start|>assistant to={n}<|message|>{args}<|eom|>"
            )))
        }
        Some("function_call_output") => {
            let n = calls
                .get(item["call_id"].as_str().context("missing call_id")?)
                .context("missing preceding function_call")?;
            let output = item["output"]
                .as_str()
                .context("expected tool output text")?
                .replace("<|", "< |");
            Ok(Some(format!(
                "<|start|>tool {n}<|message|><tool_output name=\"{n}\">\n{output}\n</tool_output><|eot|>"
            )))
        }
        _ => Ok(None),
    }
}

#[test]
fn function_reply() {
    let tools = Tools::parse(&json!({"tools": [{"type": "function", "name": "weather"}]})).unwrap();
    assert!(matches!(
        tools.finish("weather<|message|>{\"city\":\"北京\"}", true),
        Ok(Reply::Call { .. })
    ));
    assert!(tools.finish("unlisted<|message|>{}", true).is_err());
}
