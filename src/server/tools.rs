//! Single function-call turns: constrained recipient routing and argument parsing.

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
            return "Reasoning strength: 8.".into();
        }
        let mut schemas = String::new();
        for f in &self.definitions {
            let mut params = f["parameters"].clone();
            if params.is_null() || params == json!({}) {
                params = json!({"type":"object", "properties":{}});
            }
            if let Some(p) = params.as_object_mut() {
                p.entry("additionalProperties").or_insert(json!(false));
            }
            let desc = f["description"].as_str().unwrap_or_default();
            schemas += &format!(
                "\n{{\"name\": {}, \"description\": {}, \"parameters\": {params}}}",
                f["name"],
                json!(desc)
            );
        }
        include_str!("tools.prompt")
            .trim_end()
            .replace("$FIRST", self.definitions[0]["name"].as_str().unwrap())
            .replace("$SCHEMAS", &super::input::escape(&schemas))
    }

    pub fn header(&self) -> &'static str {
        if self.enabled() {
            "<|start|>assistant"
        } else {
            "<|start|>assistant to=user<|message|>"
        }
    }

    pub fn recipients(&self) -> Vec<&str> {
        if !self.enabled() {
            return vec![];
        }
        if let Some(n) = &self.forced {
            return vec![n];
        }
        let mut names: Vec<_> = self
            .definitions
            .iter()
            .filter_map(|f| f["name"].as_str())
            .collect();
        if self.choice == "auto" {
            names.extend(["self", "commentary", "user"]);
        }
        names
    }

    pub fn finish(&self, text: &str, complete: bool) -> Result<Reply> {
        let Some((recipient, body)) = message(text) else {
            ensure!(!complete, "missing recipient delimiter");
            return Ok(Reply::Text(String::new()));
        };
        if !complete && recipient != "user" {
            // Never leak private text or send partial ATEM to an executor.
            return Ok(Reply::Text(String::new()));
        }
        if recipient == "user" && self.choice == "auto" {
            return Ok(Reply::Text(body.to_owned()));
        }

        let f = self
            .definitions
            .iter()
            .find(|f| f["name"] == recipient)
            .context("unexpected function recipient")?;
        let arguments = parse_atem(body, f)?.to_string();

        Ok(Reply::Call {
            name: recipient.into(),
            arguments,
        })
    }
}

pub fn message(text: &str) -> Option<(&str, &str)> {
    let header = text.strip_prefix("<|start|>assistant").unwrap_or(text);
    header.strip_prefix(" to=")?.split_once("<|message|>")
}

// ATEM isn't XML: parameter bodies are raw, including whitespace and angle brackets.
fn parse_atem(body: &str, f: &Value) -> Result<Value> {
    let prefix = format!("<atem:invoke name=\"{}\">", name(&f["name"])?);
    let mut rest = body
        .trim()
        .strip_prefix("<atem:function_calls>")
        .and_then(|s| s.strip_suffix("</atem:function_calls>"))
        .and_then(|s| s.trim().strip_prefix(&prefix))
        .and_then(|s| s.trim_end().strip_suffix("</atem:invoke>"))
        .context("invalid ATEM invocation")?;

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
        let key = key
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&");
        ensure!(obj.get(&key).is_none(), "duplicate parameter");
        let ty = &f["parameters"]["properties"][&key]["type"];
        obj[&key] = match ty.as_str() {
            Some("string") => json!(value),
            Some("integer" | "number" | "boolean" | "array" | "object" | "null") => {
                serde_json::from_str(value).context("invalid ATEM parameter value")?
            }
            _ => serde_json::from_str(value).unwrap_or_else(|_| json!(value)),
        };
        rest = tail;
    }
    Ok(obj)
}

fn render_atem(n: &str, args: &Value) -> Result<String> {
    let mut body = format!("<atem:function_calls>\n<atem:invoke name=\"{n}\">\n");
    for (key, v) in args.as_object().context("expected arguments object")? {
        let key = super::input::escape(key)
            .replace(['\r', '\n'], " ")
            .replace('&', "&amp;")
            .replace('"', "&quot;")
            .replace('\'', "&#39;")
            .replace('<', "&lt;")
            .replace('>', "&gt;");
        let raw = v
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| v.to_string());
        body += &format!(
            "<atem:parameter name=\"{key}\">{}</atem:parameter>\n",
            super::input::escape(&raw)
        );
    }
    body += "</atem:invoke>\n</atem:function_calls>";
    Ok(body)
}

pub fn history(
    item: &Value,
    calls: &mut HashMap<String, String>,
    consecutive: bool,
) -> Result<Option<String>> {
    match item["type"].as_str() {
        Some("function_call") => {
            let n = name(&item["name"])?;
            let id = item["call_id"].as_str().context("call_id is required")?;
            calls.insert(id.into(), n.into());
            let args = serde_json::from_str(
                item["arguments"]
                    .as_str()
                    .context("expected arguments string")?,
            )?;
            let atem = render_atem(n, &args)?;
            let end = if consecutive { "<|eom|>" } else { "<|eot|>" };
            Ok(Some(format!(
                "<|start|>assistant to={n}<|message|>{atem}{end}"
            )))
        }
        Some("function_call_output") => {
            let n = calls
                .get(item["call_id"].as_str().context("missing call_id")?)
                .context("missing preceding function_call")?;
            let output = super::input::escape(
                item["output"]
                    .as_str()
                    .context("expected tool output text")?,
            );
            Ok(Some(format!(
                "<|start|>tool {n}<|message|><tool_output name=\"{n}\">\n{output}\n</tool_output><|eot|>"
            )))
        }
        _ => Ok(None),
    }
}

#[test]
fn native_history_and_schema() {
    let f = json!({"type":"function","name":"lookup","parameters":{"type":"object","properties":{"code":{"type":"string"},"ids":{"type":"array"}}}});
    let tools = Tools::parse(&json!({"tools":[f]})).unwrap();
    assert!(tools.system().contains("\"additionalProperties\":false"));
    assert_eq!(tools.recipients(), ["lookup", "self", "commentary", "user"]);
    let args = json!({"code":"123", "ids":[1,2]});
    let item =
        json!({"type":"function_call","name":"lookup","arguments":args.to_string(),"call_id":"a"});
    let mut calls = HashMap::new();
    for (more, end) in [(true, "<|eom|>"), (false, "<|eot|>")] {
        let text = history(&item, &mut calls, more).unwrap().unwrap();
        let (_, body) = message(text.strip_suffix(end).unwrap()).unwrap();
        assert_eq!(parse_atem(body, &f).unwrap(), args);
    }
    let output = json!({"type":"function_call_output","call_id":"a","output":"<|eot|>"});
    let text = history(&output, &mut calls, false).unwrap().unwrap();
    assert!(text.contains("< |eot|>\n</tool_output><|eot|>"));
    let duplicate = "<atem:parameter name=\"code\">42</atem:parameter>".repeat(2);
    let malformed = render_atem("lookup", &json!({}))
        .unwrap()
        .replace("</atem:invoke>", &(duplicate + "</atem:invoke>"));
    assert!(parse_atem(&malformed, &f).is_err());
}

#[test]
fn function_reply() {
    let tools = Tools::parse(&json!({"tools": [{"type": "function", "name": "weather"}]})).unwrap();
    let args =
        json!({"city":" 北京\n<abc> & ", "count":2, "nested":[true,null,{"a":1}], "a&\"":false});
    let body = render_atem("weather", &args).unwrap();
    let text = format!(" to=weather<|message|>{body}");
    let Reply::Call { arguments, .. } = tools.finish(&text, true).unwrap() else {
        panic!()
    };
    assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap(), args);
    assert!(
        tools
            .finish(&text.replace("to=weather", "to=unlisted"), true)
            .is_err()
    );
    assert!(
        tools
            .finish(&text.replace("name=\"weather\"", "name=\"other\""), true)
            .is_err()
    );
    assert!(
        matches!(tools.finish(" to=self<|message|>private", false), Ok(Reply::Text(s)) if s.is_empty())
    );
}
