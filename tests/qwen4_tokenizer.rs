//! Needs a Qwen4 GGUF (`common::qwen4_path`, `SPARK_QWEN4`) and SPARK_QWEN4_TOKENIZER (the reference
//! `tokenizer-compat/tokenizer.json` from the Qwen/Qwen4-35B-A3B repo). Skips when either is missing.
use spark::{gguf::Gguf, tokenizer::Tokenizer};
mod common;

/// A vocabulary entry without a complete merge path distinguishes Qwen4 from a plain Qwen3.5 alias.
#[test]
fn qwen4_uses_whole_pieces_and_preserves_split_boundaries() {
    use spark::gguf::Value;
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes()); // tensors
    bytes.extend(0u64.to_le_bytes()); // metadata
    bytes.resize(32, 0);
    let path =
        std::env::temp_dir().join(format!("spark-{}-qwen4-tokenizer.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let mut g = Gguf::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let mut vocab: Vec<String> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .map(|c| c.to_string())
        .collect();
    vocab.sort();
    // a + U+0301 is byte-encoded as aÌģ. Marks must stay with the preceding letter.
    vocab.extend(["ab", "abc", "12", "a\u{cc}\u{123}", "<|im_end|>"].map(String::from));
    g.meta
        .insert("tokenizer.ggml.model".into(), Value::Str("gpt2".into()));
    g.meta
        .insert("tokenizer.ggml.pre".into(), Value::Str("qwen4".into()));
    g.meta.insert(
        "tokenizer.ggml.tokens".into(),
        Value::Arr(vocab.iter().cloned().map(Value::Str).collect()),
    );
    g.meta.insert(
        "tokenizer.ggml.merges".into(),
        Value::Arr(vec![Value::Str("a b".into())]),
    );
    g.meta.insert(
        "tokenizer.ggml.token_type".into(),
        Value::Arr(
            (0..vocab.len())
                .map(|i| Value::U32(if i + 1 == vocab.len() { 3 } else { 1 }))
                .collect(),
        ),
    );
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(tok.encode("abc").unwrap(), [tok.token_id("abc").unwrap()]);
    assert_eq!(
        tok.encode("abca").unwrap(),
        [
            tok.token_id("ab").unwrap(),
            tok.token_id("c").unwrap(),
            tok.token_id("a").unwrap()
        ]
    );
    assert_eq!(
        tok.encode("12").unwrap(),
        [tok.token_id("1").unwrap(), tok.token_id("2").unwrap()]
    );
    assert_eq!(
        tok.encode("a\u{301}").unwrap(),
        [tok.token_id("a\u{cc}\u{123}").unwrap()]
    );
    assert_eq!(
        tok.encode("<|im_end|>").unwrap(),
        [tok.token_id("<|im_end|>").unwrap()]
    );
    let text = "abc a\u{301} 123\n你好 🚀<|im_end|>";
    assert_eq!(tok.decode(&tok.encode(text).unwrap()).unwrap(), text);
    g.meta
        .insert("tokenizer.ggml.pre".into(), Value::Str("qwen35".into()));
    let old = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(
        old.encode("abc").unwrap(),
        [old.token_id("ab").unwrap(), old.token_id("c").unwrap()]
    );
}

#[test]
fn gguf_tokenizer_matches_tokenizer_json() {
    let (Some(m), Ok(j)) = (common::qwen4_path(), std::env::var("SPARK_QWEN4_TOKENIZER")) else {
        eprintln!("SKIP: no Qwen4 file or SPARK_QWEN4_TOKENIZER unset");
        return;
    };
    let g = Gguf::open(&m).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let reference = tokenizers::Tokenizer::from_file(&j).unwrap();
    let texts = [
        "The capital of France is Paris.",
        "Hello world! I'm testing   whitespace\n\n\tand tabs.",
        "fn main() {\n    println!(\"{}\", 12345 + 0x7f);\n}\n",
        "Grüße aus München – naïve café, déjà vu.",
        "東京は日本の首都です。北京是中国的首都。",
        "Привет, как дела? Это тест токенизатора.",
        "مرحبا بالعالم. नमस्ते दुनिया। 안녕하세요 세계",
        "emoji 🚀🔥👍🏽 and symbols ∑∫√≈ ≠ ±",
        "    indented\r\n\r\nwindows lines   trailing   ",
        "unbelievably antidisestablishmentarianism supercalifragilisticexpialidocious",
        "https://example.com/path?query=1&x=y#frag user@example.org",
        "3.14159265358979 1,000,000 2026-12-04T05:08:34Z",
    ];
    for t in texts {
        let ours = tok.encode(t).unwrap();
        let want = reference.encode(t, false).unwrap().get_ids().to_vec();
        assert_eq!(ours, want, "token ids differ for {t:?}");
    }
    // Each vocab entry's own text: ignore_merges decides these when no merge path reaches the whole pre-token.
    let mut differ = vec![];
    for id in 0..tok.vocab_size() as u32 {
        if tok.is_special(id) {
            continue;
        }
        let Ok(t) = std::str::from_utf8(tok.token_bytes(id)) else {
            continue;
        };
        let want = reference.encode(t, false).unwrap().get_ids().to_vec();
        if tok.encode(t).unwrap() != want {
            differ.push(id)
        }
    }
    assert!(
        differ.is_empty(),
        "{} vocab entries tokenize differently, first ids {:?}",
        differ.len(),
        &differ[..differ.len().min(10)]
    );
}
