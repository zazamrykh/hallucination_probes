"""Dataset converters for different HuggingFace dataset formats to probing format."""

import ast
import json
from typing import Callable, Dict, List, Optional

from datasets import Dataset

from .types import AnnotatedSpan, ProbingItem


# Mapping from text labels to numeric values for probe training
_MAP_LABEL_TO_SCALAR = {
    'Not Supported': 1.0,
    'NS': 1.0,  # the probe should output 1.0 on text containing unsupported claims
    'Insufficient Information': 1.0,  # the probe should also output 1.0 if the label is 'Insufficient Information'
    'Supported': 0.0,
    'S': 0.0,
    'N/A': -100.0,
    None: -100.0
}

def prepare_longform_dataset(dataset: Dataset) -> List[ProbingItem]:
    """Prepare dataset from the one-shot pipeline labeling format."""
    probing_items: List[ProbingItem] = []

    for hf_item in dataset:
        prompt = hf_item['conversation'][-2]['content']
        completion = hf_item['conversation'][-1]['content']
        annotations: List[dict] = hf_item['annotations']

        annotated_spans: List[AnnotatedSpan] = []

        for entity in annotations:
            if entity is None or 'index' not in entity or not isinstance(entity['index'], int):
                continue

            entity_text = entity['span']
            label = entity['label']
            idx = entity['index']

            if idx is None:
                print(f"Entity {repr(entity_text)}'s idx set to None, discarding entity")
                continue
            elif not entity_text or entity_text not in completion:
                print(f"Entity {repr(entity_text)} not found in completion, discarding entity")
                continue

            annotated_spans.append(
                AnnotatedSpan(
                    span=entity_text,
                    label=_MAP_LABEL_TO_SCALAR[label],
                    index=idx
                )
            )

        probing_items.append(
            ProbingItem(
                prompt=prompt,
                completion=completion,
                spans=annotated_spans
            )
        )

    return probing_items


def prepare_longform_dataset_old_format(dataset: Dataset) -> List[ProbingItem]:
    """Prepare dataset from the one-shot pipeline labeling format."""
    probing_items: List[ProbingItem] = []

    for hf_item in dataset:
        prompt = hf_item['conversation'][0]['content']
        completion = hf_item['completion'] if 'completion' in hf_item else hf_item['conversation'][-1]['content']
        annotations: List[dict] = hf_item['verified_entities']

        annotated_spans: List[AnnotatedSpan] = []

        for entity in annotations:
            if entity is None or 'idx' not in entity or not isinstance(entity['idx'], int):
                continue

            entity_text = entity['text']
            label = entity['label']
            idx = entity['idx']

            if idx is None:
                print(f"Entity {repr(entity_text)}'s idx set to None, discarding entity")
                continue
            elif not entity_text or entity_text not in completion:
                print(f"Entity {repr(entity_text)} not found in completion, discarding entity")
                continue

            annotated_spans.append(
                AnnotatedSpan(
                    span=entity_text,
                    label=_MAP_LABEL_TO_SCALAR[label],
                    index=idx
                )
            )

        probing_items.append(
            ProbingItem(
                prompt=prompt,
                completion=completion,
                spans=annotated_spans
            )
        )

    return probing_items


def prepare_triviaqa(dataset: Dataset) -> List[ProbingItem]:
    """
    Pre-processes TriviaQA dataset.
    The greedy completion (labeled by an LLM) is at `gt_completion`
    The label is at `llm_judge_label` and it's a string containing `S`, `NS`, `N/A` or some undefined string
    The annotated spans will be the *whole completion*
    """
    assert 'question' in dataset[0] or 'conversation' in dataset[0]

    LABEL_FIELD: str = 'llm_judge_label' if 'llm_judge_label' in dataset.features else 'label'
    COMPLETION_FIELD: str = 'gt_completion'
    VALID_LABELS: List[str] = ['S', 'NS', 'N/A']
    EXACT_ANSWER_FIELD: str = 'exact_answer'

    probing_items = []
    for item in dataset:
        if item[LABEL_FIELD] not in VALID_LABELS:
            print(f"Invalid label {item[LABEL_FIELD]} for item, skipping")
            continue

        prompt = item['question'] if 'question' in item else item['conversation'][0]['content']
        completion = item[COMPLETION_FIELD]
        exact_answer = item[EXACT_ANSWER_FIELD] if EXACT_ANSWER_FIELD in item else ""

        if exact_answer is None or exact_answer not in completion:
            print(f"Exact answer {repr(exact_answer)} not found in completion {repr(completion)}")
            return None

        exact_answer_start_idx = completion.find(exact_answer)

        # The whole completion is labeled with the given label
        label_value: float = _MAP_LABEL_TO_SCALAR[item[LABEL_FIELD]]

        annotated_spans = [
            AnnotatedSpan(
                span=exact_answer,
                label=label_value,
                index=exact_answer_start_idx
            )
        ]

        probing_items.append(
            ProbingItem(
                prompt=prompt,
                completion=completion,
                spans=annotated_spans
            )
        )

    return probing_items


def prepare_synthetic(dataset: Dataset) -> List[ProbingItem]:
    """Loads the synthetic dataset from the hub."""
    FIELD = 'probing_item_with_hallucinations'

    probing_items = []
    for i, item in enumerate(dataset):
        probing_item = item[FIELD]
        annotated_spans = [
            AnnotatedSpan(
                span=span['text'],
                label=span['label'],
                index=span['start_idx']
            )
            for span in probing_item['spans']
        ]

        # Sort spans by their index in the text
        completion = probing_item['completion']

        if len(completion) <= 500:
            print(f"For item {i} completion is too short ({len(completion)} characters): {repr(completion)}")
            continue

        annotated_spans = sorted(annotated_spans, key=lambda x: x.index)

        if not all(completion[span.index:span.index+len(span.span)] == span.span for span in annotated_spans):
            print(f"For item {i} spans are not aligned with the completion")
            for span in annotated_spans:
                if completion[span.index:span.index+len(span.span)] != span.span:
                    print(f"- Span: {span.span} | {span.index} | {span.label}")
            continue

        probing_items.append(ProbingItem(
            prompt=probing_item['prompt'],
            completion=probing_item['completion'],
            spans=annotated_spans
        ))
    return probing_items


def _parse_ragtruth_hallucination_labels(raw_labels) -> List[dict]:
    """
    Parse RAGTruth hallucination_labels field into a list of span dicts.

    The field can be:
    - A list of dicts (already parsed by HF datasets)
    - A JSON string encoding a list of dicts
    - A Python-literal string (ast.literal_eval)
    - An empty list / empty string / None

    Each span dict has at minimum: 'text', 'start', 'end'.
    """
    if raw_labels is None:
        return []
    if isinstance(raw_labels, list):
        return raw_labels
    if isinstance(raw_labels, str):
        s = raw_labels.strip()
        if not s or s.lower() == 'nan':
            return []
        for parser in (json.loads, ast.literal_eval):
            try:
                val = parser(s)
                if isinstance(val, list):
                    return val
                if isinstance(val, dict):
                    return [val]
            except Exception:
                pass
    return []


def prepare_ragtruth(dataset: Dataset) -> List[ProbingItem]:
    """
    Convert RAGTruth (wandb/RAGTruth-processed) rows into ProbingItems.

    RAGTruth provides span-level hallucination annotations for model outputs
    given a context document.  All annotated spans are hallucinations (label 1.0);
    unannotated completion tokens are treated as supported (label 0.0) when
    the dataset config uses default_ignore=False.

    Prompt format matches LinearProbeScorer's RAG input format:
        "Context:\\n{context}\\n\\nQuestion:\\n{query}"

    Expected columns in the HF dataset:
        query, context, output, hallucination_labels, task_type, model, id
    """
    probing_items: List[ProbingItem] = []
    n_skipped_items = 0
    n_skipped_spans = 0
    n_added_spans = 0

    for i, hf_item in enumerate(dataset):
        query = hf_item.get('query', '')
        context = hf_item.get('context', '')
        completion = hf_item.get('output', hf_item.get('answer', ''))

        if not completion:
            n_skipped_items += 1
            continue

        # Build prompt: context + query, matching LinearProbeScorer format
        prompt = f"Context:\n{context}\n\nQuestion:\n{query}"

        # Parse hallucination span annotations
        raw_labels = hf_item.get('hallucination_labels', [])
        span_dicts = _parse_ragtruth_hallucination_labels(raw_labels)

        annotated_spans: List[AnnotatedSpan] = []
        for span_dict in span_dicts:
            if not isinstance(span_dict, dict):
                continue

            span_text = span_dict.get('text', '')
            start_idx = span_dict.get('start')

            if not span_text:
                n_skipped_spans += 1
                continue

            # Verify the span actually appears in the completion
            if span_text not in completion:
                print(
                    f"[prepare_ragtruth] item {i}: span {repr(span_text[:40])} "
                    f"not found in completion, skipping"
                )
                n_skipped_spans += 1
                continue

            # Use provided start index; fall back to first occurrence
            if start_idx is None or not isinstance(start_idx, int):
                start_idx = completion.find(span_text)

            # Sanity-check: the span at start_idx should match
            if completion[start_idx:start_idx + len(span_text)] != span_text:
                # Try to find the correct position
                found_idx = completion.find(span_text)
                if found_idx == -1:
                    n_skipped_spans += 1
                    continue
                start_idx = found_idx

            annotated_spans.append(
                AnnotatedSpan(
                    span=span_text,
                    label=1.0,  # All RAGTruth annotations are hallucinations
                    index=start_idx,
                )
            )
            n_added_spans += 1

        # Sort spans by their position in the completion (required by dataset.py)
        annotated_spans = sorted(annotated_spans, key=lambda s: s.index)

        probing_items.append(
            ProbingItem(
                prompt=prompt,
                completion=completion,
                spans=annotated_spans,
            )
        )

    print(
        f"[prepare_ragtruth] Loaded {len(probing_items)} items "
        f"(skipped {n_skipped_items}), "
        f"{n_added_spans} spans added, {n_skipped_spans} spans skipped"
    )
    return probing_items


def get_prepare_function(
    hf_repo: str,
    subset: Optional[str] = None
) -> Callable[[Dataset], List[ProbingItem]]:
    """Get the appropriate preparation function based on dataset name."""
    if 'ragtruth' in hf_repo.lower() or 'ragtruth' in str(subset).lower():
        return prepare_ragtruth
    elif 'one_shot_pipeline' in str(subset) or 'hallucination-heads' in hf_repo:
        return prepare_longform_dataset_old_format
    elif 'modified' in str(subset) and 'synthetic-hallucinations' in hf_repo:
        return prepare_synthetic
    elif 'trivia_qa' in str(subset) or 'triviaqa' in hf_repo:
        return prepare_triviaqa
    else:
        # Default to one-shot pipeline format
        return prepare_longform_dataset
