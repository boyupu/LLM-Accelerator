# Attention: 128 Tokens, Head Dimension 32

Single query, single head, float32, seed 42. Uses precomputed Q/K/V and
executes ARRAY QK -> VECTOR SOFTMAX -> ARRAY SV. All cached tokens are valid.

From the repository root in WSL:

```bash
./new_code/build/bin/run_attention model/transformer_attention_128_32
```

See [token comparison](../attention_comparison.md) and
[attention methodology](../transformer_attention_16_32/README.md).
comparison.txt/JSON contain this model's timing and output checks.
