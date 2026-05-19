"""finetune.py — Fine-tune a sentence-transformer on labeled security data.

Trains the embedding model to push malicious and benign texts apart in
embedding space, using contrastive learning with binary labels.

The fine-tuned model is saved as a directory that can be loaded by
sentence-transformers at inference time.
"""

from __future__ import annotations

from pathlib import Path

from models import cache_root
from models.config import DEFAULT_MAX_CORES
from models.data import load_training_data
from models.features import preprocess_texts
from models.resources import apply_process_limits, apply_thread_limits


def _finetuned_dir() -> Path:
    return cache_root.get() / "finetuned_embeddings"


def finetune_embeddings(
    *,
    base_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    output_dir: str | Path | None = None,
    epochs: int = 3,
    batch_size: int = 64,
    learning_rate: float = 2e-5,
    max_cores: int = DEFAULT_MAX_CORES,
    datasets_include: list[str] | None = None,
    datasets_exclude: list[str] | None = None,
    max_samples: int | None = 5000,
    val_size: float = 0.1,
    progress_callback=None,
) -> dict:
    """Fine-tune a sentence-transformer model on labeled security data.

    Uses BatchAllTripletLoss which mines hard triplets from binary labels
    within each batch — no explicit pair construction needed.

    Args:
        base_model: HuggingFace model name or path.
        output_dir: Where to save the fine-tuned model. Defaults to
            artifacts/finetuned_embeddings/{model_safe_name}/.
        epochs: Number of training epochs.
        batch_size: Batch size for training.
        learning_rate: Learning rate for AdamW optimizer.
        max_cores: CPU thread limit.
        datasets_include: Only load these datasets for training.
        datasets_exclude: Skip these datasets.
        val_size: Fraction held out for validation loss monitoring.
        progress_callback: Called with (epoch, total_epochs, train_loss).

    Returns:
        Dict with: model_path, base_model, epochs, final_loss, n_samples.
    """
    try:
        from sentence_transformers import SentenceTransformer, losses
        from sentence_transformers.evaluation import TripletEvaluator
    except ImportError:
        return {"error": "sentence-transformers not installed. Run: pip install sentence-transformers"}

    from datasets import Dataset
    from sklearn.model_selection import train_test_split

    apply_thread_limits(max_cores)
    apply_process_limits(max_cores)

    # Load and preprocess data
    texts, labels = load_training_data(
        include=datasets_include,
        exclude=datasets_exclude,
    )
    if not texts:
        return {"error": "No training data found"}

    texts = preprocess_texts(texts)

    # Subsample for CPU-friendly training
    if max_samples and len(texts) > max_samples:
        from sklearn.model_selection import train_test_split as _split
        texts, _, labels, _ = _split(
            texts, labels, train_size=max_samples, stratify=labels, random_state=42,
        )

    # Split for training vs validation
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=val_size, stratify=labels, random_state=42,
    )

    if progress_callback:
        progress_callback(0, epochs, 0.0)

    # Resolve output directory
    if output_dir is None:
        safe_name = base_model.replace("/", "_").replace("\\", "_")
        output_dir = _finetuned_dir() / safe_name
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load base model
    model = SentenceTransformer(base_model)

    # Build training dataset
    train_dataset = Dataset.from_dict({
        "sentence": train_texts,
        "label": train_labels,
    })

    # Build validation triplets for evaluation
    val_mal = [t for t, l in zip(val_texts, val_labels) if l == 1]
    val_ben = [t for t, l in zip(val_texts, val_labels) if l == 0]
    n_triplets = min(200, len(val_mal), len(val_ben))
    if n_triplets > 0:
        import random
        rng = random.Random(42)
        anchors = rng.sample(val_mal, n_triplets)
        positives = rng.sample(val_mal, n_triplets)
        negatives = rng.sample(val_ben, n_triplets)
        evaluator = TripletEvaluator(
            anchors=anchors,
            positives=positives,
            negatives=negatives,
            name="val_triplets",
        )
    else:
        evaluator = None

    # Loss: BatchAllTripletLoss mines hard triplets from (sentence, label) pairs
    loss = losses.BatchAllTripletLoss(model=model)

    # Train
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments

    # Transformers v5 renamed warmup_ratio → warmup_steps (accepts float
    # in [0, 1] meaning "fraction of total steps"). Compute it eagerly so
    # the config survives future deprecations.
    steps_per_epoch = max(1, len(train_texts) // max(1, batch_size))
    total_steps = steps_per_epoch * epochs
    args = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=int(0.1 * total_steps),
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=1,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,  # no GPU — avoids accelerator warning
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        loss=loss,
        evaluator=evaluator,
    )

    # Base-model AUROC on the val split — compute BEFORE train so we can
    # tell whether fine-tuning actually helped.
    base_val_auroc = _embed_logreg_auroc(
        SentenceTransformer(base_model), val_texts, val_labels,
    )

    trainer.train()

    # Save final model
    model.save(str(output_dir))

    # Fine-tuned AUROC on the same val split — apples-to-apples compare.
    finetuned_val_auroc = _embed_logreg_auroc(model, val_texts, val_labels)

    # Get final training loss from trainer state
    final_loss = 0.0
    if trainer.state.log_history:
        loss_entries = [e for e in trainer.state.log_history if "loss" in e]
        if loss_entries:
            final_loss = loss_entries[-1]["loss"]

    if progress_callback:
        progress_callback(epochs, epochs, final_loss)

    return {
        "model_path": str(output_dir),
        "base_model": base_model,
        "epochs": epochs,
        "final_loss": final_loss,
        "n_samples": len(train_texts),
        "embedding_dim": model.get_sentence_embedding_dimension(),
        "base_val_auroc": base_val_auroc,
        "finetuned_val_auroc": finetuned_val_auroc,
        "auroc_delta": (
            None if base_val_auroc is None or finetuned_val_auroc is None
            else float(finetuned_val_auroc - base_val_auroc)
        ),
    }


def _embed_logreg_auroc(model, texts: list[str], labels: list[int]) -> float | None:
    """Quick discriminability probe: encode texts → fit LR → AUROC on held-out half.

    Intentionally minimal: not a tuning run, just a sanity check that the
    (fine-tuned) embeddings separate the two classes better than chance.
    Returns None on degenerate input.
    """
    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import train_test_split

        y = np.asarray(labels)
        if len(np.unique(y)) < 2 or len(texts) < 20:
            return None
        emb = model.encode(texts, show_progress_bar=False)
        X_tr, X_te, y_tr, y_te = train_test_split(
            emb, y, test_size=0.3, stratify=y, random_state=42,
        )
        lr = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr, y_tr)
        return float(roc_auc_score(y_te, lr.predict_proba(X_te)[:, 1]))
    except Exception:
        return None
