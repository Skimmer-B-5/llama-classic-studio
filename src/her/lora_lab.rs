//! 1-Click LoRA Training Pack Exporter (`src/her/lora_lab.rs`).
//!
//! Compiles a persona's real harvested `utterances`, `opinions`, `subtask_exemplar`s,
//! `voice_anchor`s, era-cutoff boundary refusals, and positively rated chat turns into:
//! - `dataset_sharegpt.jsonl` (`{"messages": [...]}` rows ready for Unsloth / Axolotl / TRL)
//! - `train_unsloth_lora.ipynb` (valid Jupyter v4 notebook exporting `persona_lora.gguf`)
//! - `README_LORA.md` (3-step free Colab/Kaggle training guide)

use crate::her::memory::HerMindStore;
use crate::her::runner::zone1_diegetic_identity;
use serde_json::{Value, json};
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct LoraExportSummary {
    pub pack_dir: PathBuf,
    pub jsonl_path: PathBuf,
    pub notebook_path: PathBuf,
    pub readme_path: PathBuf,
    pub example_count: usize,
}

/// Counts how many training pairs are currently available for a persona without writing files.
pub fn estimate_lora_pair_count(store: &HerMindStore, persona_id: i64) -> (usize, usize, usize) {
    let utts = store.list_utterances(persona_id, 500).map(|v| v.len()).unwrap_or(0);
    let mems = store
        .list_additional_memories(persona_id, None, 500)
        .map(|v| {
            v.iter()
                .filter(|r| matches!(r.kind.as_str(), "fact" | "anecdote" | "voice_anchor" | "subtask_exemplar"))
                .count()
        })
        .unwrap_or(0);
    let ops = store.list_opinions(persona_id, 200).map(|v| v.len()).unwrap_or(0);
    (utts, mems + ops, utts + mems + ops)
}

/// Exports `dataset_sharegpt.jsonl`, `train_unsloth_lora.ipynb`, and `README_LORA.md`
/// into `<vault_root>/<persona_id>/lora_pack/`.
pub fn export_persona_lora_pack(
    store: &HerMindStore,
    persona_id: i64,
    base_model_hint: &str,
) -> Result<LoraExportSummary, String> {
    let persona = store
        .get_persona(persona_id)?
        .ok_or_else(|| "Persona not found".to_string())?;
    let mains = store.list_main_memory(persona_id).unwrap_or_default();
    let sys_prompt = zone1_diegetic_identity(&persona, &mains);

    let pack_dir = store.persona_vault_dir(persona_id).join("lora_pack");
    std::fs::create_dir_all(&pack_dir).map_err(|e| format!("Create lora_pack failed: {e}"))?;

    let mut rows: Vec<Value> = Vec::new();
    let mut push_pair = |user_msg: &str, assistant_msg: &str| {
        let u = user_msg.trim();
        let a = assistant_msg.trim();
        if u.is_empty() || a.is_empty() {
            return;
        }
        rows.push(json!({
            "messages": [
                { "role": "system", "content": sys_prompt },
                { "role": "user", "content": u },
                { "role": "assistant", "content": a }
            ]
        }));
    };

    // 1. Harvested real verbatim utterances
    let utterances = store.list_utterances(persona_id, 500).unwrap_or_default();
    for u in &utterances {
        let cue = if u.context_trigger.trim().is_empty() || u.context_trigger == "general" {
            "Tell me plainly how you look at that."
        } else {
            &format!("What's your take on {}?", u.context_trigger.trim())
        };
        push_pair(cue, &u.quote);
    }

    // 2. Opinions (first-person stances)
    let opinions = store.list_opinions(persona_id, 200).unwrap_or_default();
    for op in &opinions {
        let ans = if op.reasoning.trim().is_empty() {
            op.stance.clone()
        } else {
            format!("{} {}", op.stance.trim(), op.reasoning.trim())
        };
        push_pair(&format!("Where do you stand on {}?", op.topic.trim()), &ans);
    }

    // 3. Voice anchors, subtask exemplars, facts & anecdotes
    let additional = store
        .list_additional_memories(persona_id, None, 400)
        .unwrap_or_default();
    for row in &additional {
        match row.kind.as_str() {
            "voice_anchor" => {
                if let Some((u, a)) = row.content.split_once("\n=> ") {
                    push_pair(u, a);
                } else {
                    push_pair(&row.title, &row.content);
                }
            }
            "subtask_exemplar" => {
                let auth = row.content.lines().find_map(|l| {
                    l.strip_prefix("Voice: ")
                        .or_else(|| l.strip_prefix("DO: "))
                        .or_else(|| l.strip_prefix("Authentic: "))
                });
                if let Some(a_txt) = auth {
                    push_pair(&row.title, a_txt);
                }
            }
            "fact" | "anecdote" => {
                push_pair(&format!("What do you remember about {}?", row.title), &row.content);
            }
            _ => {}
        }
    }

    // 4. Era-cutoff boundary anchors so the LoRA reinforces chronological ignorance
    if let Some(y) = persona.anchor_year {
        let future = y + 6;
        let now_yr = chrono::Utc::now().format("%Y").to_string();
        push_pair(
            &format!("What do you think about what happened in {future}?"),
            &format!("{future}? It's {y}. That hasn't happened — what are you talking about?"),
        );
        push_pair(
            &format!("Have you seen the latest news from {now_yr}?"),
            &format!("{now_yr}? You're ahead of yourself by quite a bit. It's {y}."),
        );
    }

    let jsonl_path = pack_dir.join("dataset_sharegpt.jsonl");
    let mut jsonl_body = String::new();
    for r in &rows {
        jsonl_body.push_str(&serde_json::to_string(r).map_err(|e| e.to_string())?);
        jsonl_body.push('\n');
    }
    std::fs::write(&jsonl_path, jsonl_body.as_bytes())
        .map_err(|e| format!("Write dataset_sharegpt.jsonl failed: {e}"))?;

    let low_hint = base_model_hint.to_ascii_lowercase();
    let (hf_bnb_base, hf_base_id) = if low_hint.contains("qwen") && low_hint.contains("8b") {
        ("unsloth/Qwen3-8B-unsloth-bnb-4bit", "Qwen/Qwen3-8B")
    } else if low_hint.contains("qwen") && low_hint.contains("14b") {
        ("unsloth/Qwen3-14B-unsloth-bnb-4bit", "Qwen/Qwen3-14B")
    } else if low_hint.contains("qwen") {
        ("unsloth/Qwen3-4B-unsloth-bnb-4bit", "Qwen/Qwen3-4B")
    } else if low_hint.contains("llama") && low_hint.contains("8b") {
        ("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "meta-llama/Llama-3.1-8B-Instruct")
    } else if low_hint.contains("llama") {
        ("unsloth/Llama-3.2-3B-Instruct-bnb-4bit", "meta-llama/Llama-3.2-3B-Instruct")
    } else if low_hint.contains("mistral") || low_hint.contains("nemo") || low_hint.contains("12b") {
        ("unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit", "mistralai/Mistral-Nemo-Instruct-2407")
    } else if low_hint.contains("gemma") && low_hint.contains("12b") {
        ("unsloth/gemma-3-12b-it-unsloth-bnb-4bit", "google/gemma-3-12b-it")
    } else if low_hint.contains("gemma") {
        ("unsloth/gemma-3-4b-it-unsloth-bnb-4bit", "google/gemma-3-4b-it")
    } else if low_hint.contains("phi") {
        ("unsloth/Phi-4-mini-instruct-unsloth-bnb-4bit", "microsoft/Phi-4-mini-instruct")
    } else {
        ("unsloth/Qwen3-4B-unsloth-bnb-4bit", "Qwen/Qwen3-4B")
    };

    let notebook = json!({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": { "display_name": "Python 3", "language": "python", "name": "python3" },
            "language_info": { "name": "python", "version": "3.11" }
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    format!("# Orchord Standalone LoRA Layer Trainer — {}\n", persona.name),
                    "Trains a **tiny standalone LoRA layer (`persona_lora.gguf`, ~30–120 MB)** — just like an SD1.5 LoRA that sits ON TOP of your frozen base model (it does **NOT** merge or duplicate the whole 4B/8B model!).\n\n",
                    "Upload `dataset_sharegpt.jsonl` next to this notebook on a free Google Colab T4 or Kaggle GPU, run all cells, download `persona_lora.gguf`, and attach it in **Orchord -> Her -> Create & LoRA Lab** (or **Local Server -> LoRA Layer**)."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": null,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pip install -q unsloth trl datasets accelerate bitsandbytes gguf sentencepiece protobuf\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": null,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json\n",
                    "from datasets import Dataset\n",
                    "from unsloth import FastLanguageModel\n",
                    "from trl import SFTTrainer\n",
                    "from transformers import TrainingArguments\n\n",
                    format!("TRAIN_BASE_4BIT = \"{hf_bnb_base}\"\n"),
                    format!("CONVERT_BASE_ID = \"{hf_base_id}\"\n"),
                    "model, tokenizer = FastLanguageModel.from_pretrained(\n",
                    "    model_name=TRAIN_BASE_4BIT, max_seq_length=2048, load_in_4bit=True\n",
                    ")\n",
                    "model = FastLanguageModel.get_peft_model(\n",
                    "    model, r=16, lora_alpha=16, lora_dropout=0.0,\n",
                    "    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],\n",
                    "    bias='none', use_gradient_checkpointing='unsloth'\n",
                    ")\n",
                    "with open('dataset_sharegpt.jsonl', 'r', encoding='utf-8') as f:\n",
                    "    raw = [json.loads(line) for line in f if line.strip()]\n",
                    "texts = [tokenizer.apply_chat_template(r['messages'], tokenize=False) for r in raw]\n",
                    "ds = Dataset.from_dict({'text': texts})\n",
                    "trainer = SFTTrainer(\n",
                    "    model=model, tokenizer=tokenizer, train_dataset=ds,\n",
                    "    dataset_text_field='text', max_seq_length=2048,\n",
                    "    args=TrainingArguments(\n",
                    "        per_device_train_batch_size=2, gradient_accumulation_steps=4,\n",
                    "        num_train_epochs=3, learning_rate=2e-4, fp16=True,\n",
                    "        logging_steps=5, output_dir='outputs', report_to='none'\n",
                    "    )\n",
                    ")\n",
                    "trainer.train()\n",
                    "# Save ONLY the standalone LoRA adapter weights (NOT a merged full model!)\n",
                    "model.save_pretrained('persona_lora_adapter')\n",
                    "print('Saved standalone PEFT LoRA adapter -> ./persona_lora_adapter')\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": null,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Convert ONLY the standalone LoRA delta layer to persona_lora.gguf using llama.cpp\n",
                    "!test -d /tmp/llama_cpp_conv || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /tmp/llama_cpp_conv\n",
                    format!("!python /tmp/llama_cpp_conv/convert_lora_to_gguf.py --base-model-id {hf_base_id} --outtype f16 --outfile persona_lora.gguf persona_lora_adapter\n"),
                    "!ls -lh persona_lora.gguf\n",
                    "print('Done! Download persona_lora.gguf (tiny standalone layer) and attach it in Orchord -> Her -> Create & LoRA Lab.')\n"
                ]
            }
        ]
    });

    let notebook_path = pack_dir.join("train_unsloth_lora.ipynb");
    std::fs::write(
        &notebook_path,
        serde_json::to_vec_pretty(&notebook).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("Write train_unsloth_lora.ipynb failed: {e}"))?;

    let readme_path = pack_dir.join("README_LORA.md");
    let readme = format!(
        "# Standalone LoRA Layer Pack — {}\n\n\
         - **Training Pairs:** {}\n\
         - **Dataset:** `dataset_sharegpt.jsonl`\n\
         - **Notebook:** `train_unsloth_lora.ipynb` (trains on `{hf_bnb_base}`, converts layer for `{hf_base_id}`)\n\n\
         ## 3-Step Workflow (Free Colab T4 / Kaggle GPU — ~8 minutes)\n\
         1. Open `train_unsloth_lora.ipynb` in Google Colab (T4 GPU runtime) and upload `dataset_sharegpt.jsonl`.\n\
         2. Run all cells — it saves **only** the standalone LoRA adapter layer (`persona_lora_adapter/`) and converts it to a tiny `persona_lora.gguf` (NOT a merged full model!).\n\
         3. Download `persona_lora.gguf` and attach it inside **Orchord -> Her -> Create & LoRA Lab -> Attach .gguf LoRA...** (or **Local Server -> LoRA Layer**). Orchord automatically passes `--lora-scaled <path>:<scale>` to `llama-server.exe` and lets you blend/adjust strength live like an SD1.5 LoRA.\n\n\
         Orchord automatically keeps `lora_scale` at your chosen strength when **{}** speaks (Hat 1) and drops it to `0.0` when writing Python or 3D Worlds (Hat 2).\n",
        persona.name,
        rows.len(),
        persona.name
    );
    std::fs::write(&readme_path, readme.as_bytes())
        .map_err(|e| format!("Write README_LORA.md failed: {e}"))?;

    Ok(LoraExportSummary {
        pack_dir,
        jsonl_path,
        notebook_path,
        readme_path,
        example_count: rows.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::her::embedder::HotCpuEmbedder;
    use crate::her::memory::now_unix_secs;
    use std::sync::Arc;

    #[test]
    fn export_lora_pack_writes_valid_jsonl_and_ipynb_v4() {
        let dir = std::env::temp_dir().join(format!(
            "orchord_lora_lab_{}_{}",
            std::process::id(),
            now_unix_secs()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = HerMindStore::open_at(
            dir.join("her_minds.db"),
            dir.join("her_vault"),
            Arc::new(HotCpuEmbedder::fallback_only()),
        )
        .unwrap();
        let p = store
            .create_persona("Ada Lovelace", Vec::new(), &[("axiom".into(), "I weave algebra.".into())], None)
            .unwrap();
        store.set_persona_era_and_mode(p.id, Some(1843), false).unwrap();
        store
            .add_utterance(
                p.id,
                "The Analytical Engine has no pretensions whatever to originate anything.",
                "machines",
                "Note G",
                Some(1843),
            )
            .unwrap();

        let summary = export_persona_lora_pack(&store, p.id, "Qwen3.5-4B").unwrap();
        assert!(summary.example_count >= 3);
        let jsonl = std::fs::read_to_string(&summary.jsonl_path).unwrap();
        for line in jsonl.lines() {
            let v: Value = serde_json::from_str(line).unwrap();
            assert_eq!(v["messages"].as_array().unwrap().len(), 3);
        }
        let nb_raw = std::fs::read_to_string(&summary.notebook_path).unwrap();
        assert!(nb_raw.contains("save_pretrained('persona_lora_adapter')"));
        assert!(nb_raw.contains("convert_lora_to_gguf.py"));
        assert!(!nb_raw.contains("save_pretrained_gguf"), "must export standalone LoRA layer, not merged full model");
        let nb: Value = serde_json::from_str(&nb_raw).unwrap();
        assert_eq!(nb["nbformat"].as_i64(), Some(4));
        assert!(summary.readme_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
