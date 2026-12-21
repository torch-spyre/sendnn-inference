# # SPDX-License-Identifier: Apache-2.0


import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.utils.torch_utils import make_tensor_with_pad
from vllm.v1.sample.logits_processor import (
    BatchUpdate,
    LogitsProcessor,
    LogitsProcessors,
    MoveDirectionality,
)
from vllm.v1.sample.metadata import SamplingMetadata

from sendnn_inference.v1.sample.spyre_logits_processor import (
    LogitProcessorWrapper,
    SpyreBatchUpdate,
)
from sendnn_inference.v1.worker.spyre_input_batch import SamplingInputBatch, SamplingRequestState

VOCAB_SIZE = 1024
NUM_OUTPUT_TOKENS = 20
MAX_PROMPT_SIZE = 100
MAX_NUM_PROMPT_TOKENS = 64


def _remove_requests(
    input_batch: SamplingInputBatch, batch_size: int, reqs: list[SamplingRequestState]
) -> set[str]:
    """
    Remove some requests randomly from the batch and returns a set of
    request ids removed
    """

    num_reqs_to_remove = np.random.randint(0, batch_size)
    req_indices_to_remove: set[int] = set()
    for _ in range(num_reqs_to_remove):
        req_index_to_remove = np.random.randint(0, batch_size)
        req_indices_to_remove.add(req_index_to_remove)

    req_ids_to_remove: set[str] = set()
    for index in req_indices_to_remove:
        input_batch.remove_request(reqs[index].req_id)
        req_ids_to_remove.add(reqs[index].req_id)

    # FIXME: it is a bug in the current implementation that removed indices may
    # be duplicated, which can break logitsprocs tracking. Once fixed we should
    # add this assert.
    # see also: https://github.com/torch-spyre/sendnn-inference/issues/508
    # removed = input_batch.batch_update_builder.removed
    # assert len(set(removed)) == len(removed), "Duplicate removed indices"

    return req_ids_to_remove


def _construct_expected_sampling_metadata(
    reqs: list[SamplingRequestState],
    req_ids_retained: set[int],
    input_batch: SamplingInputBatch,
    device: torch.device,
) -> SamplingMetadata:
    """
    Constructs and returns the expected SamplingMetadata for this
    batch.
    """
    num_reqs = len(req_ids_retained)
    output_token_ids: list[list[int]] = [list() for _ in range(num_reqs)]
    prompt_token_ids: list[list[int]] = [list() for _ in range(num_reqs)]
    presence_penalties = [0.0 for _ in range(num_reqs)]
    frequency_penalties = [0.0 for _ in range(num_reqs)]
    repetition_penalties = [1.0 for _ in range(num_reqs)]
    top_k = [VOCAB_SIZE for _ in range(num_reqs)]
    top_p = [0.0 for _ in range(num_reqs)]
    temperature = [0.0 for _ in range(num_reqs)]
    allowed_token_ids_mask = torch.zeros(num_reqs, VOCAB_SIZE, dtype=torch.bool, device=device)

    bad_words_token_ids = {}
    for req in reqs:
        if req.req_id not in req_ids_retained:
            continue
        index_in_input_batch = input_batch.req_id_to_dense_index(req.req_id)

        output_token_ids[index_in_input_batch] = req.output_token_ids
        prompt_token_ids[index_in_input_batch] = req.prompt_token_ids
        presence_penalties[index_in_input_batch] = req.sampling_params.presence_penalty
        frequency_penalties[index_in_input_batch] = req.sampling_params.frequency_penalty
        repetition_penalties[index_in_input_batch] = req.sampling_params.repetition_penalty
        if req.sampling_params.top_k > 0:
            top_k[index_in_input_batch] = req.sampling_params.top_k
        top_p[index_in_input_batch] = req.sampling_params.top_p
        temperature[index_in_input_batch] = req.sampling_params.temperature
        if req.sampling_params.allowed_token_ids:
            allowed_token_ids_mask[index_in_input_batch][req.sampling_params.allowed_token_ids] = (
                True
            )
        if req.sampling_params.bad_words_token_ids:
            bad_words_token_ids[index_in_input_batch] = req.sampling_params.bad_words_token_ids

    return SamplingMetadata(
        temperature=torch.tensor(temperature, dtype=torch.float, device=device),
        all_greedy=False,
        all_random=True,
        top_p=None
        if all(x == 1.0 for x in top_p)
        else torch.tensor(top_p, dtype=torch.float, device=device),
        top_k=None
        if all(x == VOCAB_SIZE for x in top_k)
        else torch.tensor(top_k, dtype=torch.int, device=device),
        generators={},
        max_num_logprobs=0,
        prompt_token_ids=make_tensor_with_pad(
            prompt_token_ids,
            pad=VOCAB_SIZE,
            device=torch.device(device),
            dtype=torch.int64,
        ),
        frequency_penalties=torch.tensor(frequency_penalties, dtype=torch.float, device=device),
        presence_penalties=torch.tensor(presence_penalties, dtype=torch.float, device=device),
        repetition_penalties=torch.tensor(repetition_penalties, dtype=torch.float, device=device),
        output_token_ids=output_token_ids,
        no_penalties=(
            all(x == 0 for x in presence_penalties)
            and all(x == 0 for x in frequency_penalties)
            and all(x == 1 for x in repetition_penalties)
        ),
        allowed_token_ids_mask=allowed_token_ids_mask,
        bad_words_token_ids=bad_words_token_ids,
        logitsprocs=LogitsProcessors(),
    )


def _create_sampling_params():
    return SamplingParams(
        top_k=np.random.randint(0, 10),
        top_p=np.random.uniform(0.0, 1.0),
        presence_penalty=np.random.uniform(-2.0, 2.0),
        repetition_penalty=np.random.uniform(0.0, 2.0),
        frequency_penalty=np.random.uniform(-2.0, 2.0),
        min_tokens=np.random.randint(1, 10),
        stop_token_ids=[np.random.randint(0, VOCAB_SIZE) for _ in range(np.random.randint(10))],
        logit_bias={0: np.random.uniform(-3.0, 3.0)},
        # Normally tokenized by the API frontend; set directly here so the
        # randomized metadata test exercises bad-words index remapping.
        _bad_words_token_ids=[
            [np.random.randint(0, VOCAB_SIZE)] for _ in range(np.random.randint(0, 3))
        ],
    )


def _construct_cached_request_state(req_id_suffix: int):
    prompt_token_ids = [
        np.random.randint(0, VOCAB_SIZE) for _ in range(np.random.randint(0, MAX_PROMPT_SIZE))
    ]
    output_token_ids = [
        np.random.randint(0, VOCAB_SIZE) for _ in range(np.random.randint(0, NUM_OUTPUT_TOKENS))
    ]

    return SamplingRequestState(
        generator=None,
        req_id=f"req_id_{req_id_suffix}",
        prompt_token_ids=prompt_token_ids,
        sampling_params=_create_sampling_params(),
        output_token_ids=output_token_ids,
    )


def compare_results(sampling_metadata, expected_sampling_metadata):
    def same(t1: torch.Tensor | None, t2: torch.Tensor | None) -> bool:
        return (t1 is None and t2 is None) or (
            t1 is not None and t2 is not None and torch.allclose(t1, t2)
        )

    # Assert the actual and expected output.
    assert torch.allclose(expected_sampling_metadata.temperature, sampling_metadata.temperature)
    assert same(expected_sampling_metadata.top_p, sampling_metadata.top_p)
    assert same(expected_sampling_metadata.top_k, sampling_metadata.top_k)
    assert torch.allclose(
        expected_sampling_metadata.frequency_penalties,
        sampling_metadata.frequency_penalties,
    )
    assert torch.allclose(
        expected_sampling_metadata.presence_penalties,
        sampling_metadata.presence_penalties,
    )
    assert torch.allclose(
        expected_sampling_metadata.repetition_penalties,
        sampling_metadata.repetition_penalties,
    )

    assert torch.allclose(
        expected_sampling_metadata.prompt_token_ids, sampling_metadata.prompt_token_ids
    )
    assert expected_sampling_metadata.output_token_ids == sampling_metadata.output_token_ids
    assert expected_sampling_metadata.no_penalties == sampling_metadata.no_penalties
    if sampling_metadata.allowed_token_ids_mask:
        assert torch.allclose(
            expected_sampling_metadata.allowed_token_ids_mask,
            sampling_metadata.allowed_token_ids_mask,
        )
    assert expected_sampling_metadata.bad_words_token_ids == sampling_metadata.bad_words_token_ids


@pytest.mark.cpu
@pytest.mark.worker
@pytest.mark.parametrize("batch_size", [1, 2, 32, 64])
def test_sampling_metadata_in_input_batch(batch_size: int):
    """
    Tests the logic for managing sampling metadata in the InputBatch.

    This test involves adding a set of requests to the InputBatch,
    followed by removing a subset of them. Afterward, the batch is compacted,
    and the `make_sampling_metadata` method is invoked on the batch. The
    output of `make_sampling_metadata` is then compared against the expected
    results to ensure correctness.
    """

    device = torch.device("cpu")
    input_batch: SamplingInputBatch = SamplingInputBatch(
        max_num_reqs=batch_size,
        max_model_len=1024,
        device=device,
        pin_memory=is_pin_memory_available(),
        vocab_size=1024,
    )
    reqs: list[SamplingRequestState] = []
    req_id_reqs = {}
    # Add requests
    for req_index in range(batch_size):
        req: SamplingRequestState = _construct_cached_request_state(req_index)
        input_batch.add_request(req, req_index)
        reqs.append(req)
        req_id_reqs[req.req_id] = req

    # Remove some requests
    req_ids_to_remove = _remove_requests(input_batch, batch_size, reqs)
    req_ids_retained = set(req_id_reqs.keys()) - req_ids_to_remove

    # Generate the sampling metadata
    sampling_metadata = input_batch._make_sampling_metadata()

    # Create expected output.
    expected_sampling_metadata = _construct_expected_sampling_metadata(
        reqs, req_ids_retained, input_batch, device=torch.device(device)
    )

    compare_results(sampling_metadata, expected_sampling_metadata)

    if len(req_ids_to_remove) == 0:
        return

    # Add more requests
    for req_index in range(len(req_ids_to_remove)):
        req: SamplingRequestState = _construct_cached_request_state(req_index + batch_size)
        input_batch.add_request(req)
        reqs.append(req)
        req_ids_retained.add(req.req_id)

    sampling_metadata = input_batch._make_sampling_metadata()

    # Create expected output.
    expected_sampling_metadata = _construct_expected_sampling_metadata(
        reqs, req_ids_retained, input_batch, device=torch.device(device)
    )

    compare_results(sampling_metadata, expected_sampling_metadata)


def _make_request_state(
    req_id: str, bad_words_token_ids: list[list[int]] | None = None
) -> SamplingRequestState:
    return SamplingRequestState(
        req_id=req_id,
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(
            temperature=1.0, max_tokens=8, _bad_words_token_ids=bad_words_token_ids
        ),
    )


@pytest.mark.cpu
@pytest.mark.worker
def test_bad_words_token_ids_remapped_to_dense_index():
    """bad_words_token_ids must be keyed by dense batch index.

    The sampler uses the dict keys to index logits rows
    (vllm.v1.sample.ops.bad_words.apply_bad_words), so a sparse req_index key
    can apply one request's mask to another request's row or raise IndexError.
    """
    device = torch.device("cpu")
    input_batch = SamplingInputBatch(
        max_num_reqs=4,
        max_model_len=1024,
        device=device,
        pin_memory=is_pin_memory_available(),
        vocab_size=VOCAB_SIZE,
    )

    req_without = _make_request_state("req_without")
    req_with = _make_request_state("req_with", bad_words_token_ids=[[42]])
    input_batch.add_request(req_without, 0)
    input_batch.add_request(req_with, 1)

    # Freeing slot 0 leaves the surviving request at sparse slot 1, which is
    # dense row 0 in the logits.
    input_batch.remove_request(req_without.req_id)

    sampling_metadata = input_batch._make_sampling_metadata()
    assert sampling_metadata.bad_words_token_ids == {0: [[42]]}


@pytest.mark.cpu
@pytest.mark.worker
def test_clear_requests_clears_bad_words_token_ids():
    """clear_requests() must not leak bad words into the next request.

    ChunkedPrefillModelRunner.add_new_request() clears prefill_batch before
    adding each new request at slot 0.
    """
    device = torch.device("cpu")
    input_batch = SamplingInputBatch(
        max_num_reqs=1,
        max_model_len=1024,
        device=device,
        pin_memory=is_pin_memory_available(),
        vocab_size=VOCAB_SIZE,
    )

    input_batch.add_request(_make_request_state("first", bad_words_token_ids=[[42]]), 0)
    input_batch.clear_requests()
    assert input_batch.bad_words_token_ids == {}

    input_batch.add_request(_make_request_state("second"), 0)

    sampling_metadata = input_batch._make_sampling_metadata()
    assert sampling_metadata.bad_words_token_ids == {}


@pytest.mark.cpu
@pytest.mark.worker
def test_sampling_metadata_topk_edges():
    device = torch.device("cpu")
    input_batch: SamplingInputBatch = SamplingInputBatch(
        max_num_reqs=2,
        max_model_len=1024,
        device=device,
        pin_memory=is_pin_memory_available(),
        vocab_size=VOCAB_SIZE,
    )

    # top_k should be clamped to VOCAB_SIZE
    req = _construct_cached_request_state(0)
    # NB: sampling_params not directly settably by design
    req.sampling_params = SamplingParams(temperature=1.0, top_k=VOCAB_SIZE + 1)
    input_batch.add_request(req, 0)

    # in a batch with both greedy and sampling, default top_k should be
    # VOCAB_SIZE
    req = _construct_cached_request_state(1)
    req.sampling_params = SamplingParams(temperature=0)
    input_batch.add_request(req, 1)

    assert input_batch.top_k[0] == VOCAB_SIZE
    assert input_batch.top_k[1] == VOCAB_SIZE


@pytest.mark.cpu
@pytest.mark.worker
def test_logitproc_wrapper_pause_resume():
    """
    Verifies that LogitProcessorWrapper saves and restores the exact logitproc
    object across pause → (add new request) → resume, guaranteeing that:
    - B's per-request state is not overwritten by the new request D.
    - After resume, wrapper.logitprocs[dense_index] is the *same Python object*
      that existed before the pause (identity check), so all accumulated state
      (grammar progress, token counts, etc.) is intact.

    The batch events used here are exactly what pause_request / resume_request
    emit for a 4-slot batch with A(slot=0), B(slot=1), C(slot=2), D(slot=3):

      pause B  → paused(1,"B"), UNIDIRECTIONAL(1,2), UNIDIRECTIONAL(2,3)
      add D    → added(2, D_params)
      resume B → added(3, B_params), SWAP(3,2), SWAP(2,1), resumed(1,"B")
    """

    class TrackingLogitsProcessor(LogitsProcessor):
        """Minimal processor that records which request it belongs to."""

        def __init__(self, vllm_config, device, is_pin_memory):
            self.label: str | None = None

        def is_argmax_invariant(self) -> bool:
            return True

        def update_state(self, batch_update: BatchUpdate | None) -> None:
            if batch_update is None:
                return
            for _, params, _, _ in batch_update.added:
                self.label = f"t{params.max_tokens}"
            for _ in batch_update.removed:
                self.label = None

        def apply(self, logits: torch.Tensor) -> torch.Tensor:
            return logits

    wrapper = LogitProcessorWrapper(
        logit_processor=TrackingLogitsProcessor,
        vllm_config=None,
        device=torch.device("cpu"),
        is_pin_memory=False,
        batch_size=4,
    )

    def p(max_tokens: int) -> SamplingParams:
        return SamplingParams(max_tokens=max_tokens, temperature=0)

    # ── Step 1: add A(dense=0), B(dense=1), C(dense=2) ──────────────────────
    wrapper.update_state(
        SpyreBatchUpdate(
            batch_size=3,
            added=[(0, p(5), [], []), (1, p(10), [], []), (2, p(7), [], [])],
            removed=[],
            moved=[],
            paused=[],
            resumed=[],
        )
    )
    assert wrapper.logitprocs[0].label == "t5"
    assert wrapper.logitprocs[1].label == "t10"
    assert wrapper.logitprocs[2].label == "t7"

    b_obj = wrapper.logitprocs[1]  # hold ref to B's original logitproc object

    # ── Step 2: pause B (dense=1) ────────────────────────────────────────────
    # pause_request emits: paused(1,"B"), UNIDIRECTIONAL(1,2), UNIDIRECTIONAL(2,3)
    wrapper.update_state(
        SpyreBatchUpdate(
            batch_size=2,
            added=[],
            removed=[],
            moved=[
                (1, 2, MoveDirectionality.UNIDIRECTIONAL),
                (2, 3, MoveDirectionality.UNIDIRECTIONAL),
            ],
            paused=[(1, "B")],
            resumed=[],
        )
    )
    assert wrapper._saved.get("B") is b_obj, "B's logitproc must be in _saved"
    assert wrapper.logitprocs[0].label == "t5"  # A unchanged at dense=0
    assert wrapper.logitprocs[1].label == "t7"  # C shifted to dense=1

    # ── Step 3: add D (dense=2) while B is paused ────────────────────────────
    # add_request(D) emits: added(2, D_params)  — no moves since 2 == tmp_dense
    wrapper.update_state(
        SpyreBatchUpdate(
            batch_size=3,
            added=[(2, p(3), [], [])],
            removed=[],
            moved=[],
            paused=[],
            resumed=[],
        )
    )
    assert wrapper.logitprocs[2].label == "t3"  # D at dense=2
    assert wrapper._saved.get("B") is b_obj, "B's state must survive D being added"

    # ── Step 4: resume B (dense=1) ───────────────────────────────────────────
    # resume_request emits: added(3,B_params), SWAP(3,2), SWAP(2,1), resumed(1,"B")
    wrapper.update_state(
        SpyreBatchUpdate(
            batch_size=4,
            added=[],
            removed=[],
            moved=[
                (3, 2, MoveDirectionality.SWAP),
                (2, 1, MoveDirectionality.SWAP),
            ],
            paused=[],
            resumed=[(3, "B")],
        )
    )
    assert wrapper.logitprocs[1] is b_obj, "B's exact logitproc object must be restored"
    assert wrapper.logitprocs[0].label == "t5"  # A at dense=0
    assert wrapper.logitprocs[1].label == "t10"  # B at dense=1 (saved state)
    assert wrapper.logitprocs[2].label == "t7"  # C at dense=2
    assert wrapper.logitprocs[3].label == "t3"  # D at dense=3
    assert "B" not in wrapper._saved  # saved state consumed on resume
