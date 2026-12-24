//! Assemble the same ordered output items for JSON and SSE responses.
use super::Stream;
use crate::engine::Channel;
use anyhow::Result;
use serde_json::{Value, json};

#[derive(Default)]
pub(super) struct Blocks {
    pub items: Vec<Value>,
    current: Option<Block>,
}

struct Block {
    item: Value,
    part: Value,
    text: String,
    event: &'static str,
}

impl Block {
    fn new(channel: Channel) -> Self {
        let id = rand::random::<u128>();
        let (item, part, event) = if channel == Channel::Reasoning {
            // Muse emits reasoning text, not a separately generated summary.
            (
                json!({"id":format!("rs_{id:032x}"),"type":"reasoning","status":"in_progress","summary":[],"content":[]}),
                json!({"type":"reasoning_text","text":""}),
                "response.reasoning_text",
            )
        } else {
            let mut item = json!({"id":format!("msg_{id:032x}"),"type":"message","role":"assistant","status":"in_progress","content":[]});
            if channel == Channel::Commentary {
                item["phase"] = "commentary".into();
            }
            (
                item,
                json!({"type":"output_text","text":"","annotations":[],"logprobs":[]}),
                "response.output_text",
            )
        };
        Self {
            item,
            part,
            event,
            text: String::new(),
        }
    }

    fn payload(&self, index: usize) -> Value {
        json!({"item_id":self.item["id"],"output_index":index,"content_index":0})
    }
}

impl Blocks {
    pub fn update(
        &mut self,
        stream: &mut Option<Stream>,
        channel: Channel,
        delta: Option<&str>,
    ) -> Result<()> {
        let Some(delta) = delta else {
            return self.finish(stream, "completed");
        };
        let index = self.items.len();
        if self.current.is_none() {
            let block = Block::new(channel);
            if let Some(s) = stream {
                s.send(
                    "response.output_item.added",
                    json!({"output_index":index,"item":block.item}),
                )?;
                let mut payload = block.payload(index);
                payload["part"] = block.part.clone();
                s.send("response.content_part.added", payload)?;
            }
            self.current = Some(block);
        }
        let block = self.current.as_mut().unwrap();
        block.text.push_str(delta);
        if let Some(s) = stream {
            let mut payload = block.payload(index);
            payload["delta"] = delta.into();
            if channel != Channel::Reasoning {
                payload["logprobs"] = json!([]);
            }
            s.send(&format!("{}.delta", block.event), payload)?;
        }
        Ok(())
    }

    pub fn finish(&mut self, stream: &mut Option<Stream>, status: &str) -> Result<()> {
        let Some(mut block) = self.current.take() else {
            return Ok(());
        };
        let index = self.items.len();
        block.part["text"] = std::mem::take(&mut block.text).into();
        block.item["status"] = status.into();
        if let Some(s) = stream {
            let mut payload = block.payload(index);
            payload["text"] = block.part["text"].clone();
            if block.part["type"] == "output_text" {
                payload["logprobs"] = json!([]);
            }
            s.send(&format!("{}.done", block.event), payload)?;
            let mut payload = block.payload(index);
            payload["part"] = block.part.clone();
            s.send("response.content_part.done", payload)?;
        }
        block.item["content"] = Value::Array(vec![block.part]);
        if let Some(s) = stream {
            s.send(
                "response.output_item.done",
                json!({"output_index":index,"item":block.item}),
            )?;
        }
        self.items.push(block.item);
        Ok(())
    }
}
