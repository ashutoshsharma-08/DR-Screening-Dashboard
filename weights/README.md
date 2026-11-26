# Model weights

The five trained MaxViT-Tiny fold models are about 120 MB each, which is over
GitHub's 100 MB per-file limit, so they are not stored in this repository.

Download them from the Hugging Face Space:
https://huggingface.co/spaces/ashutosh-sharma-08/retinaguard-ai/tree/main/weights

Place all five files in this folder:

  maxvit_tiny_tf_384.in1k_fold0_best.pth
  maxvit_tiny_tf_384.in1k_fold1_best.pth
  maxvit_tiny_tf_384.in1k_fold2_best.pth
  maxvit_tiny_tf_384.in1k_fold3_best.pth
  maxvit_tiny_tf_384.in1k_fold4_best.pth

Any file name containing fold0 ... fold4 is recognised by core/engine.py.
