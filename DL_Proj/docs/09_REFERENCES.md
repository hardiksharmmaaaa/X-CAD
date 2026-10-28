# References and Verified Starting Points

Primary and official sources checked during planning on 2026-08-31.

## Core translation methods

1. Zhu, Park, Isola, and Efros. “Unpaired Image-to-Image Translation Using Cycle-Consistent Adversarial Networks.” ICCV 2017. [CVF paper](https://openaccess.thecvf.com/content_ICCV_2017/html/Zhu_Unpaired_Image-To-Image_Translation_ICCV_2017_paper.html) · [official project](https://junyanz.github.io/CycleGAN/) · [official code](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix)
2. Park, Efros, Zhang, and Zhu. “Contrastive Learning for Unpaired Image-to-Image Translation.” ECCV 2020. [ECCV paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/123540307.html) · [official code](https://github.com/taesungp/contrastive-unpaired-translation)

## Target datasets

3. Velayudhan et al. “STING-BEE: Towards Vision-Language Model for Real-World X-ray Baggage Security Inspection.” CVPR 2025, pp. 20767–20777. [CVF paper](https://openaccess.thecvf.com/content/CVPR2025/html/Velayudhan_STING-BEE_Towards_Vision-Language_Model_for_Real-World_X-ray_Baggage_Security_Inspection_CVPR_2025_paper.html) · [official project/data entry point](https://divs1159.github.io/STING-BEE/)
4. Wang, Zhang, Wen, Liu, and Wu. “Towards Real-World Prohibited Item Detection: A Large-Scale X-Ray Benchmark.” ICCV 2021 / later PIDray journal release. [CVF ICCV paper](https://openaccess.thecvf.com/content/ICCV2021/html/Wang_Towards_Real-World_Prohibited_Item_Detection_A_Large-Scale_X-Ray_Benchmark_ICCV_2021_paper.html) · [official dataset/code repository](https://github.com/lutao2021/PIDray)

The exact PIDray release, taxonomy, and citation used in the report must match the downloaded archive rather than mixing the ICCV and later release descriptions.

## X-ray synthesis context

5. Isaac-Medina, Bhowmik, Willcocks, and Breckon. “Cross-Modal Image Synthesis Within Dual-Energy X-Ray Security Imagery.” CVPR Workshops 2022. [CVF paper](https://openaccess.thecvf.com/content/CVPR2022W/PBVS/html/Isaac-Medina_Cross-Modal_Image_Synthesis_Within_Dual-Energy_X-Ray_Security_Imagery_CVPRW_2022_paper.html)
6. Duan, Wu, Mao, Yin, Xiong, and Li. “RWSC-Fusion: Region-Wise Style-Controlled Fusion Network for the Prohibited X-Ray Security Image Synthesis.” CVPR 2023, pp. 22398–22407. [CVF paper](https://openaccess.thecvf.com/content/CVPR2023/html/Duan_RWSC-Fusion_Region-Wise_Style-Controlled_Fusion_Network_for_the_Prohibited_X-Ray_Security_Image_CVPR_2023_paper.html) · [CVPR project entry](https://cvpr.thecvf.com/virtual/2023/poster/21538)

## Evaluation and implementation

7. Heusel et al. “GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.” NeurIPS 2017 (introduces FID). [NeurIPS paper](https://proceedings.neurips.cc/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html)
8. Bińkowski et al. “Demystifying MMD GANs.” ICLR 2018 (introduces KID). [OpenReview paper](https://openreview.net/forum?id=r1lUOzWCW)
9. Chong and Forsyth. “Effectively Unbiased FID and Inception Score and Where to Find Them.” CVPR 2020. [CVF paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Chong_Effectively_Unbiased_FID_and_Inception_Score_and_Where_to_Find_CVPR_2020_paper.html)
10. Parmar, Zhang, and Zhu. “On Aliased Resizing and Surprising Subtleties in GAN Evaluation.” CVPR 2022. [CVF paper](https://openaccess.thecvf.com/content/CVPR2022/html/Parmar_On_Aliased_Resizing_and_Surprising_Subtleties_in_GAN_Evaluation_CVPR_2022_paper.html) · [clean-fid code](https://github.com/GaParmar/clean-fid)
11. ASTRA Toolbox documentation and papers. [Official documentation](https://astra-toolbox.com/) · [official repository](https://github.com/astra-toolbox/astra-toolbox)
12. TIGRE tomography toolbox. [Official repository](https://github.com/CERN/TIGRE)

## Citation corrections to carry into the report

- Fill in publication years/pages for every reference; the supplied proposal truncates several entries.
- Cite STING-BEE/STCray as CVPR 2025.
- Verify whether the required PIDray citation should be the ICCV 2021 paper or a later journal version for the archive actually used.
- Correct the CUT title in the proposal (“Contrastive Learning...”) and the sentence typos in the training/evaluation sections.

