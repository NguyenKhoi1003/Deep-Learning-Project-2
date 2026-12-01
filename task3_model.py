import argparse
import csv
import json
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import tensorflow as tf
ROOT = Path(__file__).resolve().parent
HEIGHT, WIDTH = 64, 512
TIME_STEPS = WIDTH // 4
# 1. Build CRNN model
def build_model(num_classes, dropout=0.2):
    L = tf.keras.layers
    inputs = L.Input((HEIGHT, WIDTH, 3))
    x = inputs
    for filters, pool in [(64, (2, 2)), (128, (2, 2)), (256, None),
                          (256, (2, 1)), (256, (2, 1))]:
        x = L.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        if pool: x = L.MaxPooling2D(pool)(x)
    x = L.Permute((2, 1, 3))(x)
    x = L.Reshape((TIME_STEPS, x.shape[2] * x.shape[3]))(x)
    x = L.Dense(256, activation="relu")(x)
    x = L.Bidirectional(L.LSTM(256, return_sequences=True))(x)
    x = L.Dropout(dropout)(x)
    x = L.Bidirectional(L.LSTM(256, return_sequences=True))(x)
    return tf.keras.Model(inputs, L.Dense(num_classes)(x))
# 2. Load data
def load_data(manifest, vocabulary):
    vocab = json.loads(vocabulary.read_text(encoding="utf-8"))
    char_to_id = {c: int(i) for c, i in vocab["char_to_id"].items()}
    id_to_char = {int(i): c for c, i in vocab["id_to_char"].items()
                  if int(i) != int(vocab["blank_id"])}
    blank_id, num_classes = int(vocab["blank_id"]), int(vocab["num_classes"])

    if (not 0 <= blank_id < num_classes or len(char_to_id) != num_classes - 1
            or set(char_to_id.values()) != set(range(num_classes)) - {blank_id}
            or id_to_char != {i: c for c, i in char_to_id.items()}
            or any(len(c) != 1 or unicodedata.normalize("NFC", c) != c for c in char_to_id)):
        raise ValueError("Invalid vocabulary.")
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"crop_path", "text", "split"} <= set(reader.fieldnames or []):
            raise ValueError("Manifest requires crop_path, text and split.")
        rows = list(reader)
    splits = {"train": [], "val": [], "test": []}
    for row in rows:
        if row["split"] not in splits: continue
        path = ROOT / row["crop_path"]
        text = unicodedata.normalize("NFC", row["text"] or "")
        min_steps = len(text) + sum(a == b for a, b in zip(text, text[1:]))
        if not text or min_steps > TIME_STEPS: raise ValueError(f"Invalid CTC label: {path}")
        if set(text) - char_to_id.keys(): raise ValueError(f"Unknown character: {path}")
        if not path.is_file(): raise FileNotFoundError(path)
        splits[row["split"]].append((str(path), text))
    if any(not samples for samples in splits.values()): raise ValueError("An empty data split was found.")
    return splits, char_to_id, id_to_char, blank_id, num_classes
def make_dataset(samples, char_to_id, batch_size, shuffle=False):
    paths = [p for p, _ in samples]
    targets = np.full((len(samples), max(len(t) for _, t in samples)), -1, np.int32)
    for i, (_, text) in enumerate(samples): targets[i, :len(text)] = [char_to_id[c] for c in text]
    def load(path, target):
        image = tf.image.convert_image_dtype(tf.io.decode_png(tf.io.read_file(path), channels=3), tf.float32)
        return tf.ensure_shape(image, (HEIGHT, WIDTH, 3)), target
    data = tf.data.Dataset.from_tensor_slices((paths, targets))
    if shuffle: data = data.shuffle(len(paths))
    return data.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
# 3. CTC loss and decoding
def ctc_loss(blank_id):
    def loss(y_true, logits):
        y_true = tf.cast(y_true, tf.int32)
        lengths = tf.reduce_sum(tf.cast(y_true >= 0, tf.int32), axis=1)
        return tf.nn.ctc_loss(tf.maximum(y_true, 0), logits, lengths,
                              tf.fill(tf.shape(lengths), TIME_STEPS),
                              logits_time_major=False, blank_index=blank_id)
    return loss
def decode(sequence, id_to_char, blank_id):
    result, previous = [], None
    for token in sequence:
        if token != previous and token != blank_id: result.append(id_to_char[int(token)])
        previous = token
    return "".join(result)
def edit_distance(ref, hyp):
    previous = list(range(len(hyp) + 1))
    for i, char in enumerate(ref, 1):
        current = [i]
        for j, pred in enumerate(hyp, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (char != pred)))
        previous = current
    return previous[-1]
# 4. Evaluation metrics
def score(pairs):
    if not pairs: raise ValueError("Cannot evaluate an empty dataset.")
    errors = sum(edit_distance(ref, hyp) for ref, hyp in pairs)
    chars = sum(len(ref) for ref, _ in pairs)
    return errors / chars if chars else 0.0, sum(ref == hyp for ref, hyp in pairs) / len(pairs)


def regression_metrics(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    errors = actual - predicted
    mae, rmse = np.mean(np.abs(errors)), np.sqrt(np.mean(errors ** 2))
    denominator = np.sum((actual - np.mean(actual)) ** 2)
    r2 = 1 - np.sum(errors ** 2) / denominator if denominator else float("nan")
    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2), "NSE": float(r2)}
def numeric_metrics(pairs):
    actual, predicted, valid = [], [], 0
    for ref, hyp in pairs:
        if len(ref) == 11 and len(hyp) == 11 and ref[4:11].isdigit() and hyp[4:11].isdigit():
            actual.extend(map(int, ref[4:11])); predicted.extend(map(int, hyp[4:11])); valid += 1
    metrics = regression_metrics(actual, predicted) if actual else {
        "MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan"), "NSE": float("nan")}
    metrics.update(valid_samples=valid, total_samples=len(pairs),
                   coverage=valid / len(pairs) if pairs else 0.0)
    return metrics
# 5. Prediction and evaluation
def predict(model, dataset, id_to_char, blank_id):
    pairs = []
    for images, targets in dataset:
        tokens = np.argmax(model.predict_on_batch(images), axis=-1)
        for target, sequence in zip(targets.numpy(), tokens):
            ref = "".join(id_to_char[int(i)] for i in target if i >= 0)
            pairs.append((ref, decode(sequence, id_to_char, blank_id)))
    return pairs
def evaluate(model, dataset, id_to_char, blank_id, name):
    pairs = predict(model, dataset, id_to_char, blank_id)
    cer, exact = score(pairs)
    numeric = numeric_metrics(pairs)

    print(f"\\n{'=' * 50}\\n{name} Evaluation\\n{'=' * 50}")
    print(f"CER: {cer:.4f} ({cer:.2%}) | Exact Match: {exact:.4f} ({exact:.2%})")
    for key in ("MAE", "RMSE", "R2", "NSE"): print(f"{key}: {numeric[key]:.4f}")
    print(f"Coverage: {numeric['valid_samples']}/{numeric['total_samples']} ({numeric['coverage']:.2%})")
    for ref, hyp in pairs[:10]: print(f"Label: {ref} | Prediction: {hyp}")
    return {"CER": float(cer), "Exact_Match": float(exact), **numeric}
def error_analysis(pairs):
    missed, groups = Counter(), {}
    for ref, hyp in pairs:
        groups.setdefault(len(ref), []).append((ref, hyp))
        for tag, start, end, _, _ in SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
            if tag != "equal": missed.update(ref[start:end])
    print("\\nMost missed characters:", missed.most_common(10))
    print("CER by label length:", {n: round(score(group)[0], 4) for n, group in sorted(groups.items())})
    print("Incorrect predictions:")
    for ref, hyp in [p for p in pairs if p[0] != p[1]][:10]: print(f"Label={ref!r} | Prediction={hyp!r}")
# 6. Training callback and compilation
class CERMetrics(tf.keras.callbacks.Callback):
    def __init__(self, dataset, id_to_char, blank_id, prefix="val_", examples=3):
        super().__init__()
        self.dataset, self.id_to_char = dataset, id_to_char
        self.blank_id, self.prefix, self.examples = blank_id, prefix, examples
    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        pairs = predict(self.model, self.dataset, self.id_to_char, self.blank_id)
        cer, exact = score(pairs)
        logs.update({f"{self.prefix}cer": cer, f"{self.prefix}exact": exact})
        print(f"\\n{self.prefix}cer={cer:.4f} | {self.prefix}exact={exact:.4f}")
        for ref, hyp in pairs[:self.examples]: print(f"Label: {ref} | Prediction: {hyp}")
        if self.prefix == "overfit_" and cer == 0: self.model.stop_training = True
def compile_model(num_classes, blank_id, lr, dropout=0.2, weight_decay=1e-2):
    model = build_model(num_classes, dropout)
    optimizer = tf.keras.optimizers.AdamW(lr, weight_decay=weight_decay, global_clipnorm=5.0)
    optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=optimizer, loss=ctc_loss(blank_id), jit_compile=False)
    return model
# 7. Train model
def main(args):
    tf.keras.utils.set_random_seed(args.seed)
    splits, char_to_id, id_to_char, blank_id, num_classes = load_data(args.manifest, args.vocabulary)

    if args.overfit:
        rng = np.random.default_rng(args.seed)
        samples = [splits["train"][i] for i in rng.permutation(len(splits["train"]))[:args.overfit]]
        data = make_dataset(samples, char_to_id, args.batch_size)
        model = compile_model(num_classes, blank_id, args.learning_rate, 0, 0)
        model.fit(data, epochs=300, verbose=2,
                  callbacks=[CERMetrics(data, id_to_char, blank_id, "overfit_"),
                             tf.keras.callbacks.TerminateOnNaN()])
        return
    output = args.output_dir
    weights, backup = output / "best.weights.h5", output / "backup"
    log, vocab_copy = output / "training_log.csv", output / "vocabulary.json"
    vocab_text = args.vocabulary.read_text(encoding="utf-8")

    if weights.exists() and not backup.exists(): raise FileExistsError(f"{output} has a finished run. Use another --output-dir.")
    if backup.exists() and (not vocab_copy.exists() or vocab_copy.read_text(encoding="utf-8") != vocab_text):
        raise ValueError("Vocabulary differs from the interrupted run.")
    output.mkdir(parents=True, exist_ok=True)
    vocab_copy.write_text(vocab_text, encoding="utf-8")
    best_cer = None
    if backup.exists() and log.exists():
        with log.open(newline="") as file:
            best_cer = min((float(row["val_cer"]) for row in csv.DictReader(file) if row.get("val_cer")), default=None)
    train_data = make_dataset(splits["train"], char_to_id, args.batch_size, True)
    val_data = make_dataset(splits["val"], char_to_id, args.batch_size)
    test_data = make_dataset(splits["test"], char_to_id, args.batch_size)
    model = compile_model(num_classes, blank_id, args.learning_rate)
    monitor = {"monitor": "val_cer", "mode": "min"}
    model.fit(train_data, validation_data=val_data, epochs=args.epochs, verbose=2, callbacks=[
        CERMetrics(val_data, id_to_char, blank_id),
        tf.keras.callbacks.ModelCheckpoint(str(weights), save_best_only=True, save_weights_only=True,
                                           initial_value_threshold=best_cer, **monitor),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, min_delta=1e-4, min_lr=1e-6, **monitor),
        tf.keras.callbacks.EarlyStopping(patience=12, min_delta=1e-4, **monitor),
        tf.keras.callbacks.CSVLogger(str(log), append=backup.exists()),
        tf.keras.callbacks.BackupAndRestore(str(backup)),
        tf.keras.callbacks.TerminateOnNaN(),
    ])
    if not weights.exists(): raise FileNotFoundError("Best checkpoint was not created.")
    model.load_weights(str(weights))
    val_results = evaluate(model, val_data, id_to_char, blank_id, "Validation")
    test_results = evaluate(model, test_data, id_to_char, blank_id, "Test")
    error_analysis(predict(model, val_data, id_to_char, blank_id))
    result_path = output / "evaluation_results.json"
    result_path.write_text(json.dumps({"validation": val_results, "test": test_results},
                                      indent=4, ensure_ascii=False, allow_nan=True), encoding="utf-8")
    print(f"\\nEvaluation results saved to: {result_path}")
# 8. Arguments
def parse_args():
    task_dir = ROOT / "outputs" / "task3"
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=task_dir / "processed_manifest.csv")
    parser.add_argument("--vocabulary", type=Path, default=task_dir / "character_vocabulary.json")
    parser.add_argument("--output-dir", type=Path, default=task_dir / "model_v3")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overfit", type=int, default=0, metavar="N")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.learning_rate) <= 0 or args.overfit < 0:
        parser.error("Invalid numeric argument.")
    for name in ("manifest", "vocabulary", "output_dir"):
        path = getattr(args, name)
        setattr(args, name, path if path.is_absolute() else ROOT / path)
    return args
if __name__ == "__main__":
    main(parse_args())
