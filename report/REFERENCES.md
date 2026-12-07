# Reference material

Articles, dataset and tools used in the project. Full citations are in the report bibliography and in
`references.bib`. Published articles are listed rather than copied, because their copyright belongs to
the publishers.

## Dataset

| Resource | Use in the project | Link |
|---|---|---|
| RSNA Knee Abnormality Detection AI Challenge (Kaggle) | All MRI studies, radiology reports and the 12 target labels; 4,407 studies, 58 with full expert labels | https://www.kaggle.com/competitions/rsna-knee-abnormality-detection |

The data may not be redistributed, so no images, reports or identifiers are included in this package.

## Articles

| # | Reference | Use in the project |
|---|---|---|
| 1 | Radiological Society of North America, RSNA Knee Abnormality Detection AI Challenge, 2026. | Dataset |
| 2 | N. Bien et al., "Deep-learning-assisted diagnosis for knee magnetic resonance imaging: Development and retrospective validation of MRNet," *PLOS Medicine* 15(11): e1002699, 2018. https://doi.org/10.1371/journal.pmed.1002699 | Max pooling, late fusion, MRNet-style baseline |
| 3 | Z. Qiu et al., "Learning co-plane attention across MRI sequences for diagnosing twelve types of knee abnormalities," *Nature Communications* 15: 7637, 2024. | Cross-plane attention (CoPAS idea) |
| 4 | Z. Xie et al., "Development of a multi-task deep learning system for classification of nine common knee abnormalities on MRI," *eClinicalMedicine* 89: 103534, 2025. | Related work (KAMRNet) |
| 5 | N. Belton et al., "Optimising knee injury detection with spatial attention and validating localisation ability," MIUA 2021, LNCS 12722, Springer. | Related work (MPFuseNet) |
| 6 | B. Astuto et al., "Automatic deep learning-assisted detection and grading of abnormalities in knee MRI studies," *Radiology: Artificial Intelligence* 3(3): e200165, 2021. | Related work |
| 7 | M. Ilse, J. M. Tomczak, M. Welling, "Attention-based deep multiple instance learning," ICML 2018, PMLR 80: 2127-2136. https://arxiv.org/abs/1802.04712 | Gated attention slice pooling |
| 8 | Qwen Team, "Qwen2.5 technical report," 2024. https://arxiv.org/abs/2412.15115 | Weak labels from radiology reports |
| 9 | E. B. Wilson, "Probable inference, the law of succession, and statistical inference," *Journal of the American Statistical Association* 22(158): 209-212, 1927. | Wilson gate for weak labels |
| 10 | A. Krizhevsky, I. Sutskever, G. E. Hinton, "ImageNet classification with deep convolutional neural networks," NeurIPS 25, 2012. | AlexNet in the MRNet-style baseline |
| 11 | K. He, X. Zhang, S. Ren, J. Sun, "Deep residual learning for image recognition," CVPR 2016. https://arxiv.org/abs/1512.03385 | ResNet18 slice encoder |
| 12 | A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," NeurIPS 32, 2019. https://arxiv.org/abs/1912.01703 | Deep learning framework |
| 13 | F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR* 12: 2825-2830, 2011. https://jmlr.org/papers/v12/pedregosa11a.html | Metrics and logistic plane combiner |

## Tools

| Tool | Version or setting | Use | Link |
|---|---|---|---|
| Python | 3.10 or later (CI uses 3.12) | All code | https://www.python.org |
| PyTorch and torchvision | Kaggle: PyTorch 2.11, CUDA 12.8; CI: CPU build | Models, training, ImageNet ResNet18 and AlexNet weights | https://pytorch.org |
| scikit-learn, NumPy, pandas | see `3_Code/requirements-ci.txt` | Metrics, data handling | https://scikit-learn.org |
| pydicom, Pillow, matplotlib | Kaggle defaults | DICOM reading, image processing, figures | https://pydicom.github.io |
| Hugging Face Transformers, Qwen2.5-3B-Instruct | run locally in the Kaggle session | Weak-label extraction from reports | https://huggingface.co/Qwen/Qwen2.5-3B-Instruct |
| Kaggle notebooks | Tesla T4 GPU | Training and evaluation; private notebook griraj/module-1 | https://www.kaggle.com |
| Git, GitHub, GitHub Actions | `.github/workflows/tests.yml` | Version control and CI | https://github.com/griraj/Knee-Abnormality-FYP |
| LaTeX | pdfTeX / XeLaTeX | Final report | https://www.latex-project.org |
| Claude Code and Claude (Anthropic) | | Disclosed in report Appendix B (Form 13) | https://www.anthropic.com |
