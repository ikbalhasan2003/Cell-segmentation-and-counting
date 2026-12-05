# Session 5 protocol locked before scoring

Compare FG96_balanced and FG128_matched exactly as recorded in Session 4 lock.json. Both use CLAHE 2, blur 3, threshold 0.50, kernel 1 and minimum area 10. Peak ratio and distance are 0.40 and 5 px for FG96, 0.55 and 7 px for FG128. Use CPU, four Torch threads and one OpenCV thread.

Use the saved DSB 2018 536/67/67 seed-42 split and all 15 BBBC003 manifest pairs. Preserve historical benchmark decoding and separately verify app parity on identical uploaded RGB arrays. No tuning. Count error is prediction minus reference. Lower absolute error and higher exact counts are better. Use Session 3 maximum-cardinality one-to-one matching at IoU >= 0.5, with summed IoU as secondary objective. Report arithmetic image means of precision, recall and F1. A merge covers >=50% of each of at least two references, a split has >=20% of one reference in each of at least two predictions, a miss has zero overlap, and under-half coverage is summed prediction overlap below 50%. BBBC003 supports counts only.

For release, require higher DSB mean F1, no increase in DSB or BBBC count MAE, and no increase in DSB mean merges, splits or misses. Flag slower runtime and the spatially matched dense cluster failure separately. Require all app contracts to pass. Use the demos descriptively, as sparse is already in DSB test and the other two are in training.
