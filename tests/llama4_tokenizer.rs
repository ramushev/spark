//! `tokenizer.ggml.pre = "llama4"` on a small in-memory vocabulary; no model file needed.
use spark::{
    gguf::{Gguf, Value},
    tokenizer::Tokenizer,
};

#[test]
fn llama4_uses_the_gpt4o_split_and_its_end_tokens() {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes()); // tensors
    bytes.extend(0u64.to_le_bytes()); // metadata
    bytes.resize(32, 0);
    let path = std::env::temp_dir().join(format!(
        "spark-{}-llama4-tokenizer.gguf",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let mut g = Gguf::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();

    let mut vocab: Vec<String> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .map(|c| c.to_string())
        .collect();
    vocab.sort();
    let n_plain = vocab.len() + 4;
    vocab.extend(["12", "123", "34", "aB"].map(String::from));
    vocab.extend(["<|end_of_text|>", "<|eom|>", "<|eot|>"].map(String::from));
    let strs = |v: &[String]| Value::Arr(v.iter().cloned().map(Value::Str).collect());
    let types = (0..vocab.len()).map(|i| Value::U32(if i < n_plain { 1 } else { 3 }));
    for (k, v) in [
        ("model", Value::Str("gpt2".into())),
        ("pre", Value::Str("llama4".into())),
        ("tokens", strs(&vocab)),
        (
            "merges",
            strs(&["1 2", "12 3", "3 4", "a B"].map(String::from)),
        ),
        ("token_type", Value::Arr(types.collect())),
    ] {
        g.meta.insert(format!("tokenizer.ggml.{k}"), v);
    }

    let tok = Tokenizer::from_gguf(&g).unwrap();
    let id = |t: &str| tok.token_id(t).unwrap();
    // Digits split in threes from the left, so "34" is never merged.
    assert_eq!(tok.encode("1234").unwrap(), [id("123"), id("4")]);
    // A lowercase to uppercase change starts a new word, so "aB" is never merged.
    assert_eq!(tok.encode("aB").unwrap(), [id("a"), id("B")]);
    for t in ["<|eot|>", "<|eom|>", "<|end_of_text|>"] {
        assert_eq!(tok.encode(t).unwrap(), [id(t)]);
        assert!(tok.eos_ids().contains(&id(t)), "{t} must end generation");
    }
    let text = "Hello, World's 12345\r\n\n  你好 🚀 naïve<|eot|>";
    assert_eq!(tok.decode(&tok.encode(text).unwrap()).unwrap(), text);
}
