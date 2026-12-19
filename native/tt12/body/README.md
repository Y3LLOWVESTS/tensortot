# What does preserving the hidden state cost?

Tandem loads each packed Q4 block once per eight rows and decodes the lower and upper nibbles together. Each unpacked half is shared across high, low and tail activation digits. The integer partial sums fit in signed 16 bits. Correct for the weight zero point, combine the digits in the original order with radix 254 and apply the original block scales. The fixed-history audit compares every final state bit and the new keys and values in all six layers with TeamFine.

Mixed drops the third digit in the feed-forward module of layers four through six. The attention projections keep three digits. Combined and Blend add the four-bit interval head to Tandem and Mixed respectively. Accuracy against Dense remains empirical because TeamFine approximates Dense.

A separate depth experiment fits a linear map from each of the first five normalized layer outputs to the full state on the 64 training starts. An observer records intermediate states, and the complete head picks the winner after each map. Exit3 and Exit5 also generate freely with those maps. Wide uses the first attention output before the first feed-forward module. In the fixed-history audit, compare Wide's exact same scores restricted to 256 IDs and opened to the full vocabulary.

```bash
bash scripts/tt12.sh screen
d="$(cat runs/tt12/latest)"
cat "$d"/{warm,novel}-depth.tsv
```

With 1,280 fixed decisions the layer totals were 505, 509, 556, 647, 857 and 1,280. The final position in this comparison uses TeamFine directly. It has no learned exit map. The earlier linear exits lose information or fail to reconstruct it. This experiment makes no claim about every possible nonlinear exit.
