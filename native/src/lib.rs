mod model;
use model::{Checkpoint, Config, Result};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

const RESOURCE: &str = "jtransformers_model";
const TEXT_LIMIT: usize = 1_000_000;
const CHECKPOINT_LIMIT: usize = 16_000_000;

#[derive(Default)]
struct Store {
    next: u64,
    models: HashMap<u64, Checkpoint>,
}

fn store() -> &'static Mutex<Store> {
    static STORE: OnceLock<Mutex<Store>> = OnceLock::new();
    STORE.get_or_init(|| {
        Mutex::new(Store {
            next: 1,
            models: HashMap::new(),
        })
    })
}

fn put(model: Checkpoint) -> Result<Value> {
    let mut store = store().lock().map_err(|_| "model store is unavailable")?;
    let id = store.next;
    store.next = id.checked_add(1).ok_or("model handle space exhausted")?;
    store.models.insert(id, model);
    Ok(ject_native::resource(id, RESOURCE))
}

fn id(value: &Value) -> Result<u64> {
    let tag = value
        .get("$ject_resource")
        .ok_or("expected a jtransformers model")?;
    if tag.get("type").and_then(Value::as_str) != Some(RESOURCE) {
        return Err("expected a jtransformers model".into());
    }
    tag.get("id")
        .and_then(Value::as_u64)
        .ok_or_else(|| "invalid model handle".into())
}

fn with_model(value: &Value, func: impl FnOnce(&mut Checkpoint) -> Result<Value>) -> Result<Value> {
    let handle = id(value)?;
    let mut store = store().lock().map_err(|_| "model store is unavailable")?;
    func(
        store
            .models
            .get_mut(&handle)
            .ok_or("model handle is no longer valid")?,
    )
}

fn unsigned(value: &Value, name: &str) -> Result<usize> {
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("{name} must be a nonnegative integer"))
}

fn number(value: &Value, name: &str) -> Result<f64> {
    value
        .as_f64()
        .filter(|n| n.is_finite())
        .ok_or_else(|| format!("{name} must be a finite number"))
}

fn seed(value: &Value) -> Result<u64> {
    value
        .as_u64()
        .ok_or_else(|| "seed must be a nonnegative integer".into())
}

fn text<'a>(value: &'a Value, limit: usize, name: &str) -> Result<&'a str> {
    let data = value
        .as_str()
        .ok_or_else(|| format!("{name} must be a string"))?;
    if data.len() > limit {
        return Err(format!("{name} exceeds {limit} bytes"));
    }
    Ok(data)
}

fn token_ids(value: &Value, limit: usize) -> Result<Vec<usize>> {
    let tokens = value.as_array().ok_or("tokens must be an array")?;
    if tokens.len() > limit {
        return Err(format!("expected at most {limit} tokens"));
    }
    tokens
        .iter()
        .map(|token| unsigned(token, "token ID"))
        .collect()
}

fn batch(value: &Value) -> Result<Vec<Vec<usize>>> {
    let windows = value
        .as_array()
        .ok_or("windows must be an array of token arrays")?;
    if windows.len() > 32 {
        return Err("expected at most 32 token windows".into());
    }
    windows.iter().map(|w| token_ids(w, 65)).collect()
}

fn alphabet(value: &Value) -> Result<Vec<char>> {
    let values = value.as_array().ok_or("vocabulary must be an array")?;
    if !(1..=256).contains(&values.len()) {
        return Err("vocabulary needs 1..256 unique Unicode characters".into());
    }
    let mut seen = HashSet::new();
    values
        .iter()
        .map(|v| {
            let mut chars = v.as_str().ok_or("not a vocabulary string")?.chars();
            let symbol = chars.next().ok_or("empty vocabulary symbol")?;
            if chars.next().is_some() || !seen.insert(symbol) {
                return Err("vocabulary must contain unique single Unicode characters".into());
            }
            Ok(symbol)
        })
        .collect()
}

fn except_arity(function: &str) -> Result<Value> {
    Err(format!("invalid call to jtransformers.{function}"))
}

fn call(function: &str, args: Vec<Value>) -> Result<Value> {
    match (function, args.as_slice()) {
        ("create", [vocab, context, width, heads, layers, rng]) => {
            let config = Config {
                vocab_size: unsigned(vocab, "vocab_size")?,
                context: unsigned(context, "context")?,
                width: unsigned(width, "width")?,
                heads: unsigned(heads, "heads")?,
                layers: unsigned(layers, "layers")?,
            };
            put(Checkpoint::new(config, seed(rng)?)?)
        }
        ("stats", [model]) => with_model(model, |m| {
            Ok(json!({
                "config": m.config, "parameters": m.weights.len(), "step": m.step
            }))
        }),
        ("loss", [model, windows]) => {
            let windows = batch(windows)?;
            with_model(model, |m| Ok(json!(m.loss(&windows)?)))
        }
        ("train_step", [model, windows, lr]) => {
            let windows = batch(windows)?;
            let lr = number(lr, "learning_rate")?;
            with_model(model, |m| {
                let (loss, grad_norm) = m.train(&windows, lr)?;
                Ok(json!({"loss": loss, "gradient_norm": grad_norm, "step": m.step}))
            })
        }
        ("logits", [model, tokens]) => {
            let tokens = token_ids(tokens, 64)?;
            with_model(model, |m| Ok(json!(m.logits(&tokens)?)))
        }
        ("generate", [model, prompt, additional, temperature, rng]) => {
            let prompt = token_ids(prompt, 4096)?;
            let additional = unsigned(additional, "additional")?;
            let temperature = number(temperature, "temperature")?;
            let rng = seed(rng)?;
            with_model(model, |m| {
                Ok(json!(m.generate(&prompt, additional, temperature, rng)?))
            })
        }
        ("serialize", [model]) => with_model(model, |m| {
            serde_json::to_string(m)
                .map(Value::String)
                .map_err(|e| format!("cannot encode checkpoint: {e}"))
        }),
        ("deserialize", [checkpoint]) => {
            let raw = text(checkpoint, CHECKPOINT_LIMIT, "checkpoint")?;
            let model: Checkpoint =
                serde_json::from_str(raw).map_err(|e| format!("invalid checkpoint JSON: {e}"))?;
            model.validate()?;
            put(model)
        }
        ("vocabulary", [source]) => {
            let symbols: BTreeSet<_> = text(source, TEXT_LIMIT, "corpus")?.chars().collect();
            if !(1..=256).contains(&symbols.len()) {
                return Err("corpus must contain 1..256 distinct Unicode characters".into());
            }
            Ok(json!(symbols
                .into_iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()))
        }
        ("encode", [source, vocab]) => {
            let indexes: HashMap<_, _> = alphabet(vocab)?
                .into_iter()
                .enumerate()
                .map(|(i, c)| (c, i))
                .collect();
            let tokens: Result<Vec<_>> = text(source, TEXT_LIMIT, "text")?
                .chars()
                .map(|c| {
                    indexes
                        .get(&c)
                        .copied()
                        .ok_or_else(|| format!("character {c:?} is absent from the vocabulary"))
                })
                .collect();
            Ok(json!(tokens?))
        }
        ("decode", [tokens, vocab]) => {
            let values = alphabet(vocab)?;
            let tokens = token_ids(tokens, TEXT_LIMIT)?;
            let data: Result<String> = tokens
                .into_iter()
                .map(|i| {
                    values
                        .get(i)
                        .copied()
                        .ok_or_else(|| format!("token {i} is absent from the vocabulary"))
                })
                .collect();
            Ok(json!(data?))
        }
        ("windows", [tokens, context, stride]) => {
            let tokens = token_ids(tokens, TEXT_LIMIT)?;
            let context = unsigned(context, "context")?;
            let stride = unsigned(stride, "stride")?;
            if !(1..=64).contains(&context) || !(1..=context).contains(&stride) {
                return Err("context must be 1..64 and stride must be 1..context".into());
            }
            if tokens.len() * (context + 1) / stride > 4_000_000 {
                return Err("window output exceeds the materialization limit".into());
            }
            let windows: Vec<_> = tokens.windows(context + 1).step_by(stride).collect();
            Ok(json!(windows))
        }
        ("__drop_resource", [handle]) => {
            let handle = handle.as_u64().ok_or("invalid model id")?;
            store()
                .lock()
                .map_err(|_| "model store is unavailable")?
                .models
                .remove(&handle);
            Ok(Value::Null)
        }
        _ => except_arity(function),
    }
}

ject_native::ject_plugin!(
    "jtransformers",
    [
        "create",
        "stats",
        "loss",
        "train_step",
        "logits",
        "generate",
        "serialize",
        "deserialize",
        "vocabulary",
        "encode",
        "decode",
        "windows"
    ],
    call
);
