# Compare Qwen4 tool calls before and after prefix reuse

This is an opt-in companion to `yasakani.qwen4_qualify`. It uses one local Qwen4
engine and a DFlash2 block-8 draft. It compares a direct greedy loop with the
actual `/v1/chat/completions` handler on an ephemeral loopback port. It never
executes the tools. Use synthetic data: the report includes parsed arguments
and token IDs at the first mismatch. No model download or server changes are
required.

From the repository root, set `MODEL`, `LIB` and `DRAFT` to a compatible model
directory, Qwen4 library and draft file. Use a machine with room to load a
separate model. The commands below use Bash and the normal Python dependencies.

```bash
export PYTHONPATH="$PWD/python"
run=(python -B -m tools.quality.qwen4_tool_replay)
cases=tools/quality/qwen4_tool_cases.jsonl
model=(--model-dir "$MODEL" --dll "$LIB" --draft on --dflash2 "$DRAFT")
"${run[@]}" --cases "$cases" --label fresh --output fresh.jsonl "${model[@]}"
"${run[@]}" --cases "$cases" --label primed --output primed.jsonl \
  --prime parcel "${model[@]}"
```

Each JSONL input has an `id`, `messages`, `tools`, `effort`, and one `expected`
function (`name`, `arguments`). Use single-turn, text-only cases. The defaults
are temperature 0, seed 42, and an 8,192-token ceiling. Pass the same options
for steering, PLE storage, KV, context and other engine settings in both runs.
`--order http-first` reverses the default order for a second check.

## Reading the diagnostic

Read the JSON records printed alongside the loader messages. `first_difference`
uses a zero-based index; `null` means identical sequences, or an exhausted side
inside a mismatch. Inspect `prompt_ids` before `output_ids`. A prompt mismatch
is an input difference, not evidence about verification. The trace records raw
IDs from the engine, not text re-encoded from the HTTP response. `draft_widths`
compares the actual numbers proposed per draft pass. It does not compare logits.

Normally both paths start with a reset. `--prime parcel` reserves the `parcel`
case and sends it untimed before each measured HTTP request. The two HTTP calls
share the same runner and live engine state, not a TCP connection. The direct
comparison still starts fresh. A primer must yield a partial cache hit; the
measured row records `cached_tokens`. If the prompt IDs agree, `split` is a
third control: reset, prefill that many tokens, then prefill
the suffix and decode. `matches_http` compares every generated ID. This helps
distinguish a prefill boundary effect from a need for previous request state.
It does not establish which kernel, precision choice or batch shape caused it.

`flight` asks about SKY102 on February 8 without specifying a year. `flight-single`
removes two unrelated tools; `flight-literal` additionally tells the model to
copy the date literally. The expected month/day is a test policy, not a property
enforced by a string schema. Look at the argument as well as the first differing
token. Outputs can diverge and still yield the same tool call.

## Pair two drafts or two builds

For a timing-only run, omit the direct loop with `--order http-only`. Keep the
case file and primer policy fixed. Compare two labels; list the baseline files
first. Use new output paths. Rotate execution order across trials.

```bash
for trial in 1 2; do
  order=(base other)
  if [[ $trial == 2 ]]; then order=(other base); fi
  for label in "${order[@]}"; do
    draft=$DRAFT
    if [[ $label == other ]]; then draft=$OTHER_DRAFT; fi
    "${run[@]}" --cases "$cases" --label "$label" --trial "$trial" \
      --order http-only --output "$label-$trial.jsonl" \
      --model-dir "$MODEL" --dll "$LIB" --draft on --dflash2 "$draft"
  done
done
"${run[@]}" --compare base-{1,2}.jsonl other-{1,2}.jsonl
```

The timer covers the instrumented loopback POST through reading the response,
including server processing. It excludes model loading, the primer, the direct
loop, and the split control. There is no separate warm-up: a fresh first
request may include first-use costs. Use identical order and priming settings
when comparing labels. This is not uninstrumented server throughput.
The four examples exercise the tool; use a larger, representative suite for
performance conclusions. Do not compare the fresh and primed files above
directly: reserving `parcel` changes the set of measured cases.

For each ID and label the comparator takes the median over trials, then reports
paired savings (positive favors the second label), including a subset with
identical output hashes across all repetitions. The `durations` p95 is nearest
rank over individual HTTP measurements. Correctness counts individual requests:
one exact parsed function and argument object, with a complete finish. Additional
calls, wrong arguments and truncations count against success and remain in the
latency sample. The comparator rejects missing pairs, duplicate rows, inconsistent
prompt hashes, cache lengths or expectations, and nonpositive or nonfinite times.
