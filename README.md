# SEED-VII 情绪识别与跨被试评估

> **开发记录**　本地 MATLAB 文件时间为 2025 年 12 月 24 日，涵盖特征读取、线性 SVM、按被试划分和留一评估。2026 年 12 月 15 日整理代码，统一入口名称和数据目录配置。

MATLAB 课程研究。使用差分熵特征与线性 SVM 进行六类情绪识别，比较不同的数据划分方式。

## 运行

准备获准使用的特征数据，在 MATLAB 中将工作目录切换到本仓库。设置环境变量 SEED_VII_DATA，指向含 1.mat 至 20.mat 的特征目录。loadSEEDVIIData.m 优先读取 de_LDS_ 前缀的特征。需要 Statistics and Machine Learning Toolbox。

```matlab
setenv('SEED_VII_DATA', fullfile(pwd, 'data'))
main_emotion_recognition_LinearSVM
main_emotion_recognition_LinearSVM_SubjectSplit
```

## 如何解读

随机划分使用 70% 样本训练。固定被试划分使用前 18 人训练、后 2 人测试。原始实验笔记分别记录 82.83% 与 37.82% 准确率。两版训练函数存在差别，不能将全部差异归因于划分方法。LOSO_cross_validation.m 是另一项留一评估实验。仓库只含代码，未附原始数据和预计算结果。
