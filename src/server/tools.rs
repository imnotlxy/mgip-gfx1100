//! Single function-call turns: constrained recipient routing and argument parsing.

use super::input::{FrameGroup, Param, content};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;

pub struct Tools {
    pub definitions: Vec<Value>,
    pub choice: Value,
    forced: Option<String>,
    pub reasoning: Value,
    strength: u16,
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

        let reasoning = &v["reasoning"];
        ensure!(
            reasoning.is_null() || reasoning.is_object(),
            "expected reasoning object"
        );
        let strength = match &reasoning["effort"] {
            Value::Null => 8,
            Value::String(s) => match s.as_str() {
                "none" => 0,
                "minimal" | "low" => 8,
                "medium" => 32,
                "high" => 256,
                "xhigh" => 512,
                _ => bail!("invalid reasoning.effort"),
            },
            _ => bail!("invalid reasoning.effort"),
        };
        Ok(Self {
            reasoning: reasoning.clone(),
            strength,
            definitions,
            choice,
            forced,
        })
    }

    pub fn enabled(&self) -> bool {
        !self.definitions.is_empty() && self.choice != "none"
    }

    pub fn routed(&self) -> bool {
        self.enabled() || self.return_reasoning()
    }

    pub fn return_reasoning(&self) -> bool {
        self.strength > 0 && !self.reasoning.is_null()
    }

    pub fn system(&self) -> String {
        let strength = format!("Reasoning strength: {}.", self.strength.max(8));
        if !self.enabled() {
            if self.return_reasoning() {
                return format!(
                    "{strength}\n\n# Valid recipients: \"self\", \"commentary\", \"user\"."
                );
            }
            return strength;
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
            .replace("$STRENGTH", &strength)
            .replace("$FIRST", self.definitions[0]["name"].as_str().unwrap())
            .replace("$SCHEMAS", &super::input::escape(&schemas))
    }

    pub fn header(&self) -> &'static str {
        if self.routed() {
            "<|start|>assistant"
        } else {
            "<|start|>assistant to=user<|message|>"
        }
    }

    pub fn recipients(&self) -> Vec<&str> {
        if !self.enabled() {
            return if self.return_reasoning() {
                vec!["self", "commentary", "user"]
            } else {
                vec![]
            };
        }
        if let Some(n) = &self.forced {
            return if self.return_reasoning() {
                vec!["self", n]
            } else {
                vec![n]
            };
        }
        let mut names: Vec<_> = self
            .definitions
            .iter()
            .filter_map(|f| f["name"].as_str())
            .collect();
        if self.return_reasoning() || (self.choice == "auto" && self.strength > 0) {
            names.push("self");
        }
        if self.choice == "auto" {
            names.extend(["commentary", "user"]);
        }
        names
    }

    pub fn parse_call(&self, text: &str) -> Result<(String, String)> {
        let (recipient, body) = message(text).context("missing recipient delimiter")?;

        let f = self
            .definitions
            .iter()
            .find(|f| f["name"] == recipient)
            .context("unexpected function recipient")?;
        let arguments = parse_atem(body, f)?.to_string();

        Ok((recipient.into(), arguments))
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
    calls: &mut HashMap<String, Option<String>>,
    consecutive: bool,
    media: &mut Vec<FrameGroup>,
    index: usize,
) -> Result<Option<String>> {
    let param = |field: &str| Param(format!("input[{index}].{field}"));
    let call_id = || {
        item["call_id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .context("nonempty call_id is required")
            .with_context(|| param("call_id"))
    };
    match item["type"].as_str() {
        Some("reasoning") => {
            let parts = item["content"]
                .as_array()
                .filter(|a| !a.is_empty())
                .or_else(|| item["summary"].as_array());
            let mut body = vec![];
            for part in parts.into_iter().flatten() {
                body.push(part["text"].as_str().context("expected reasoning text")?);
            }
            if body.is_empty() {
                return Ok(Some(String::new()));
            }
            Ok(Some(format!(
                "<|start|>assistant to=self<|message|>{}<|eom|>",
                super::input::escape(&body.join("\n\n"))
            )))
        }
        Some("function_call") => {
            let n = name(&item["name"]).with_context(|| param("name"))?;
            let id = call_id()?;
            if calls.contains_key(id) {
                return Err(anyhow::anyhow!("duplicate function call ID").context(param("call_id")));
            }
            let args = serde_json::from_str(
                item["arguments"]
                    .as_str()
                    .context("expected arguments string")
                    .with_context(|| param("arguments"))?,
            )
            .with_context(|| param("arguments"))?;
            let atem = render_atem(n, &args).with_context(|| param("arguments"))?;
            calls.insert(id.into(), Some(n.into()));
            let end = if consecutive { "<|eom|>" } else { "<|eot|>" };
            Ok(Some(format!(
                "<|start|>assistant to={n}<|message|>{atem}{end}"
            )))
        }
        Some("function_call_output") => {
            let pending = calls
                .get_mut(call_id()?)
                .context("missing preceding function_call")
                .with_context(|| param("call_id"))?;
            let n = pending
                .as_deref()
                .context("duplicate function_call_output")
                .with_context(|| param("call_id"))?;
            // Only escape user-supplied text. Escaping the assembled output would
            // destroy image/video placeholders and desynchronize vision embeddings.
            let output = content(&item["output"], media, &format!("input[{index}].output"))?;
            let rendered = format!(
                "<|start|>tool {n}<|message|><tool_output name=\"{n}\">\n{output}\n</tool_output><|eot|>"
            );
            *pending = None;
            Ok(Some(rendered))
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
        calls.clear();
        let text = history(&item, &mut calls, more, &mut vec![], 0)
            .unwrap()
            .unwrap();
        let (_, body) = message(text.strip_suffix(end).unwrap()).unwrap();
        assert_eq!(parse_atem(body, &f).unwrap(), args);
    }
    let output = json!({"type":"function_call_output","call_id":"a","output":"<|eot|>"});
    let text = history(&output, &mut calls, false, &mut vec![], 1)
        .unwrap()
        .unwrap();
    assert!(text.contains("< |eot|>\n</tool_output><|eot|>"));
    let duplicate = "<atem:parameter name=\"code\">42</atem:parameter>".repeat(2);
    let malformed = render_atem("lookup", &json!({}))
        .unwrap()
        .replace("</atem:invoke>", &(duplicate + "</atem:invoke>"));
    assert!(parse_atem(&malformed, &f).is_err());
}

#[test]
fn multimodal_tool_history_preserves_order_and_escaping() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
    let image = |rgb: [u8; 3]| {
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(&rgb, 1, 1, ExtendedColorType::Rgb8)
            .unwrap();
        json!({"type":"input_image","detail":"low","image_url":format!("data:image/png;base64,{}", STANDARD.encode(png))})
    };
    let mut calls = HashMap::new();
    let mut media = vec![];
    for (i, id) in ["a", "b"].iter().enumerate() {
        let call = json!({"type":"function_call","name":format!("read_{id}"),"arguments":"{}","call_id":id});
        history(&call, &mut calls, i == 0, &mut media, i).unwrap();
    }
    let output = json!({"type":"function_call_output","call_id":"b","output":[
        image([255,0,0]), {"type":"input_text","text":"<|patch|>"}, image([0,0,255])
    ]});
    let text = history(&output, &mut calls, false, &mut media, 2)
        .unwrap()
        .unwrap();
    assert!(text.starts_with("<|start|>tool read_b<|message|>"));
    assert!(text.contains("<|image_end|>< |patch|><|image_start|>"));
    assert_eq!(text.matches("<|patch|>").count(), 128);
    assert_eq!(media.len(), 2);
    assert_eq!((media[0].pixels[0], media[1].pixels[0]), (1., -1.));
    let output = json!({"type":"function_call_output","call_id":"a","output":[{"type":"input_text","text":"done"}]});
    let text = history(&output, &mut calls, false, &mut media, 3)
        .unwrap()
        .unwrap();
    assert!(text.starts_with("<|start|>tool read_a<|message|>"));
    assert!(text.contains("\ndone\n</tool_output>"));
    assert!(history(&output, &mut calls, false, &mut media, 4).is_err());
}

#[test]
fn reasoning_strength_and_replay() {
    for (level, strength) in [
        ("minimal", 8),
        ("low", 8),
        ("medium", 32),
        ("high", 256),
        ("xhigh", 512),
    ] {
        for functions in [json!([]), json!([{"type":"function","name":"lookup"}])] {
            let tools =
                Tools::parse(&json!({"tools":functions,"reasoning":{"effort":level}})).unwrap();
            assert!(
                tools
                    .system()
                    .contains(&format!("Reasoning strength: {strength}."))
            );
            assert!(tools.recipients().contains(&"self"));
        }
    }
    let off = Tools::parse(
        &json!({"tools":[{"type":"function","name":"lookup"}],"reasoning":{"effort":"none"}}),
    )
    .unwrap();
    assert!(!off.recipients().contains(&"self"));
    assert!(Tools::parse(&json!({"reasoning":{"effort":"bogus"}})).is_err());
    let item = json!({"type":"reasoning","content":[{"type":"reasoning_text","text":"a<|eot|>"}],"summary":[]});
    assert_eq!(
        history(&item, &mut HashMap::new(), true, &mut vec![], 0)
            .unwrap()
            .unwrap(),
        "<|start|>assistant to=self<|message|>a< |eot|><|eom|>"
    );
}

#[test]
fn function_reply() {
    let tools = Tools::parse(&json!({"tools": [{"type": "function", "name": "weather"}]})).unwrap();
    let args =
        json!({"city":" 北京\n<abc> & ", "count":2, "nested":[true,null,{"a":1}], "a&\"":false});
    let body = render_atem("weather", &args).unwrap();
    let text = format!(" to=weather<|message|>{body}");
    let (_, arguments) = tools.parse_call(&text).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap(), args);
    assert!(
        tools
            .parse_call(&text.replace("to=weather", "to=unlisted"))
            .is_err()
    );
    assert!(
        tools
            .parse_call(&text.replace("name=\"weather\"", "name=\"other\""))
            .is_err()
    );
    assert!(tools.parse_call(" to=self<|message|>private").is_err());
}
