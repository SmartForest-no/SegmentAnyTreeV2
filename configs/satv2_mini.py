# SegmentAnyTreeV2-mini (satv2-mini): the reported network, pruned to 21.1 M parameters (20.3 M used at inference).
# Compared with segmentanytreev2_forinstance_v3.py: 6 instead of 12 blocks and 256 instead of 384 channels in the
# fourth encoder stage, and low-rank positional-encoding convolutions (rank C/4) in the three coarse encoder stages and
# the two coarse decoder stages. Weights: weights/satv2_mini.pth. Used by `--model satv2-mini`.
_base_ = ['segmentanytreev2_forinstance_v3.py']
model = dict(backbone=dict(enc_depths=(3, 3, 3, 6, 3), dec_depths=(2, 2, 2, 2),
                           enc_channels=(48, 96, 192, 256, 192), enc_num_head=(3, 6, 12, 16, 32),
                           enc_cpe_rank=(0, 0, 48, 64, 48), dec_cpe_rank=(0, 0, 64, 96)))
