# Whole-model BACA scaling pilot (#60)

Compare original Unified BACA with an opt-in 6M inference budget. Use seeds 1701–1703 from scratch at both sizes, the same V8K tokenizer, gain 0.125, four passes and identical training rows per seed. No warm starts, external weights, derived-answer training or evaluation feedback. Leave the external benchmark sealed. Evaluate the final step of every fit.

Use the coherent v6.0 stream for 1,536 updates, each with 16 filtered story windows and 16 forward game windows. Every 16th step moves the first 20 tokens into two scoped episodic pages, observes five more tokens, then predicts the remaining 35, with a second event closing after 15 visible tokens. Other steps predict 59 tokens per window. Use fused AdamW (0.001, decay 0.01), 24 warmup steps, 96 decay steps, clip norm 1, BF16 autocast and FP32 parameters. All inference parameters participate in the optimizer. No auxiliary training heads contribute.

Compare fresh story loss and top-one accuracy, two-token free continuation, ordered vs rotated prior pages, strict earlier wheel pairs and joint success on the four v6.0 exception renderings. Record timing and peak training allocations. These scores describe short runs on the original architecture. The v6.0 continuation scores use a different starting point and architecture.
