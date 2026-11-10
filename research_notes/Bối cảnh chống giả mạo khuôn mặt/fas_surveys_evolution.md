# Evolution of Face Anti-Spoofing (FAS) / Presentation Attack Detection (PAD), 2000s to 2025, as told by survey papers

Method note: "Verified" means the claim was read in a fetched page or full text (Ramachandra & Busch full PDF was read locally; Yu et al. via ar5iv, first ~100k of ~196k characters plus a second pass; other items via arXiv/ACM/CVF/IJCAI/PMC abstract pages). Anything tagged **[UNVERIFIED]** comes from background knowledge or search snippets only and has no fetched source. Several fetches (Now Publishers, MDPI, IEEE Xplore) returned 403, so those surveys are cited from abstracts and search-result metadata only.

---

## 1. Which are the key survey papers (exact titles, authors, venue, year, URL/DOI)?

### Takeaway
The backbone of the literature context is four surveys: Galbally, Marcel & Fierrez 2014 (IEEE Access), Ramachandra & Busch 2017 (ACM CSUR; hand-crafted era), Yu et al. TPAMI 2023 (deep-learning era, first to cover domain generalization), and Kong et al. 2023 (physical plus digital attacks). For 2024-2025 I found only a few general FAS surveys (Huang et al. APSIPA 2024, Xing et al. Applied Sciences 2025, Ham et al. IEEE Access 2025). I found no dedicated survey on CLIP/ViT/foundation-model FAS or on unified physical-digital detection. That area is covered by method and benchmark papers.

### Cited Findings
- **Galbally, Marcel, Fierrez (2014)**, "Biometric Antispoofing Methods: A Survey in Face Recognition", IEEE Access vol. 2, pp. 1530-1552, DOI 10.1109/ACCESS.2014.2381273. It reviews about a decade of antispoofing work, with a focus on face, and covers methods, evaluation databases and future outlook. — [DOAJ record](https://doaj.org/article/74bd2ab10fb44d7f8ced17675598bcc3); [JRC repository](https://publications.jrc.ec.europa.eu/repository/handle/JRC93461). (Abstract-level only; full text not read.)
- **Ramachandra & Busch (2017)**, "Presentation Attack Detection Methods for Face Recognition Systems: A Comprehensive Survey", ACM Computing Surveys 50(1), Article 8, March 2017, 37 pp., DOI 10.1145/3038924. Full text read. It states that it contributes (a) an overview of PAD techniques, databases and competitions, (b) a common-framework evaluation of **14** static SOTA PAD techniques, (c) a vulnerability analysis of the VeriLook COTS system against three artifact types, (d) a preliminary identical-twins analysis, and (e) the ISO/IEC 30107-1:2016 and ISO/IEC DIS 30107-3 standards. — [PDF (author copy)](https://christoph-busch.de/files/Raghavendra-FacePAD-survey-ACM-2017.pdf); DOI http://dx.doi.org/10.1145/3038924
  - It names two earlier surveys, Hadid (2014; "brief overview") and Galbally et al. (2014a), and says both lack a common evaluation framework and a COTS vulnerability analysis. — same PDF
  - Author-name caveat: the ACM reference uses "Raghavendra Ramachandra"; some listings invert the name order. — same PDF
- **Yu, Qin, Li, Zhao, Lei, Zhao**, "Deep Learning for Face Anti-Spoofing: A Survey", arXiv 2106.14948 (v1 28 Jun 2021, v3 2 Sep 2022); IEEE TPAMI vol. 45, no. 5, pp. 5609-5631, 2023, DOI 10.1109/TPAMI.2022.3215850 (online-first 2022). Described as "the first comprehensive review of recent advances in deep learning based FAS". It covers (i) supervision beyond binary labels (pseudo depth etc.), (ii) domain generalization and open-set evaluation, and (iii) multi-modal and specialized-sensor FAS (depth, infrared, light field, flash). — [arXiv abs](https://arxiv.org/abs/2106.14948); [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2106.14948); volume/pages/DOI from catalog records via [DHI catalog](https://katalog.dhi-paris.fr/vufind/Record/NLM347753108/Description) and [research.fi](https://research.fi/en/results/publication/0668697423) (as reported in a search summary; I did not open these pages directly).
  - Its own positioning of earlier work: surveys before 2018 "mainly focus" on handcrafted methods; surveys from 2018 to 2020 cover fewer than 50 deep methods and fewer than 15 old, small-scale datasets, mostly single-RGB; and "no existing reviews consider the issues about unseen domain generalization". This survey covers more than 100 methods. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.14948)
  - Repo: https://github.com/ZitongYu/DeepFAS (named in search results).
- **Ming, Visani, Luqman, Burie (2020)**, "A Survey on Anti-Spoofing Methods for Facial Recognition with RGB Cameras of Generic Consumer Devices", Journal of Imaging 6(12):139, 15 Dec 2020. It proposes a typology (liveness-cue, texture-cue, 3D-geometric-cue, multiple-cues, new trends such as NAS, zero/few-shot and domain adaptation) and reviews more than 50 influential methods from two decades. — [PMC8321190](https://pmc.ncbi.nlm.nih.gov/articles/PMC8321190/)
- **Hernandez-Ortega, Fierrez, Morales, Galbally**, "Introduction to Presentation Attack Detection in Face Biometrics and Recent Advances", arXiv 2111.11794 (23 Nov 2021). It is a chapter of the Handbook of Biometric Anti-Spoofing (the arXiv page text I fetched says "Third Edition"; a search summary said "Second Edition", so the edition is inconsistent across sources). Covers attack instruments, PAD countermeasures and public datasets. — [arXiv](https://arxiv.org/abs/2111.11794)
- **Kong, Wang, Li**, "Digital and Physical Face Attacks: Reviewing and One Step Further", arXiv 2209.14692 (29 Sep 2022); published in APSIPA Transactions on Signal and Information Processing, vol. 12 (2023) per the Now Publishers listing. It reviews physical (print, replay, 3D mask) and digital attacks, and states that "joint physical and digital face attack detection" has not been covered by previous surveys. — [arXiv](https://arxiv.org/abs/2209.14692); [Now Publishers listing (as surfaced by search; page itself returned 403)](https://www.nowpublishers.com/article/Details/SIP-2022-0069)
- **Huang, Chong, Hsu, Hsu, Chiang, Chen, Hsu (National Tsing Hua University)**, "A Survey on Deep Learning-based Face Anti-Spoofing", APSIPA Trans. Signal and Information Processing 13(1), e34, 9 Dec 2024 (received 3 Aug 2024, accepted 12 Oct 2024), DOI 10.1561/116.20240053. It groups methods into two-class and one-class FAS, and covers cross-domain settings (DG, DA, source-free DA), vision-language models and acoustic features (per abstract/snippet). — [Now Publishers](https://www.nowpublishers.com/article/Details/SIP-20240053); [open-access PDF](https://nowpublishers.com/article/OpenAccessDownload/SIP-20240053) (both returned 403 to me; metadata is from search-result text only, **full text not read**).
- **Xing, Tan, Qamar, Jiao (2025)**, "Face Anti-Spoofing Based on Deep Learning: A Comprehensive Survey", Applied Sciences 15(12):6891, 18 Jun 2025, DOI 10.3390/app15126891. — [MDPI](https://www.mdpi.com/2076-3417/15/12/6891) (403 on fetch; authorship/date from a [library record found by search](https://library.kab.ac.ug/Record/doaj-art-af874dc4f5674d0998db59db56d00923/Description)). Content not read.
- **Ham, Saptawijaya, Arymurthy (2025)**, "Domain Generalization and Domain Adaptation Approaches for Face Anti-Spoofing: A Survey", IEEE Access vol. 13, pp. 149390-149408, DOI 10.1109/ACCESS.2025.3592034. It reviews state-of-the-art methods evaluated under the leave-one-domain-out protocol and the OCIM benchmark. — [UI Scholar record](https://scholar.ui.ac.id/en/publications/domain-generalization-and-domain-adaptation-approaches-for-face-a/)
- **Post-2025 context only (outside the requested window, from search snippets, not opened):** arXiv 2604.19196 "Benchmarking Vision Foundation Models for Domain-Generalizable Face Anti-Spoofing" (dated April 2026 per the search summary; 15 vision foundation models) and arXiv 2607.26993 "Foundation Models for Face Presentation Attack Detection: A Unified Linear-Probing Benchmark". These are benchmarks, not surveys. — [2604.19196](https://arxiv.org/html/2604.19196), [2607.26993](https://arxiv.org/pdf/2607.26993)

### Inferences
- The "classic citation chain" for a one-page context section is Galbally 2014 -> Ramachandra & Busch 2017 -> Yu et al. 2022/2023 -> Kong et al. 2023 -> Huang 2024 / Ham 2025.
- The lack of a foundation-model-specific FAS survey up to 2025 is itself a notable gap that a literature-context section can state carefully ("to our knowledge, surveys through 2025 do not yet cover CLIP/MLLM-based FAS in depth").

### Gaps
- **"Yu et al., Face anti-spoofing: progress and challenges"**: I could not find any paper with this title (three searches). Likely a mis-remembered title; the closest is Yu et al. TPAMI 2023. **Do not cite it as-is.**
- **"Liu et al. on DG-FAS" survey**: I found no survey by a "Liu" on DG-FAS. DG is covered in a dedicated section of Yu et al. and in Ham et al. 2025. (Liu-authored *method* papers exist, e.g. Deep Tree Learning, see Q2, but are not surveys.)
- Full text of Huang 2024, Xing 2025, Ham 2025 and Galbally 2014 not read (paywall/403).
- No 2023-2025 survey specific to ViT/CLIP/foundation-model FAS or unified physical-digital detection was found; searches returned only method/dataset/challenge papers.

---

## 2. Successive eras: years, representative methods, key idea, limitation motivating the next era

### Takeaway
Surveys describe a progression: (1) liveness cues and handcrafted texture/frequency features, (2) hybrid and end-to-end CNN binary classification, (3) auxiliary/pixel-wise supervision (depth, rPPG, reflection), (4) domain generalization and zero-shot/unknown-attack detection, (5) pre-trained ViT/CLIP/MLLM approaches, and (6) unified physical+digital detection. Eras overlap; the year boundaries below are my synthesis (inferences) anchored to dated papers.

### Cited Findings

**Era 1: Liveness cues and handcrafted features (approx. 2004-2016)**
- Ramachandra & Busch split PAD into hardware-based (sensor characteristics e.g. light-field camera and multispectral reflectance, blink detection, challenge-response) and software-based (static: texture, frequency, hybrid; dynamic: motion/spatio-temporal). — [R&B 2017 PDF](https://christoph-busch.de/files/Raghavendra-FacePAD-survey-ACM-2017.pdf)
- Frequency: early work used Fourier spectrum analysis (Li et al. 2004) to detect photo attacks; later DCT, DoG and high-frequency components. Moire-pattern plus shape-deformation features (Patel et al. 2015) were evaluated on photo and video attacks (public, 1,000 subjects). — same PDF
- Blink detection (e.g. Kollreider et al. 2008, using conditional random fields) was widely used, but the survey shows it is spoofable by a mask with eye holes or by video replay. — same PDF
- Texture: the first LBP-based face PAD was Maatta et al. 2011 (LBP, LPQ variants); LBP and variants were evaluated on replay attacks (Chingovska et al. 2012); the survey states LBP and variants "can be found to be applicable", especially for print attacks. — same PDF
- Yu et al. summarise the era: "human liveness cues" (eye-blinking, head/face movement, gaze, remote physiological signals/rPPG) and handcrafted descriptors (LBP, SIFT, SURF, HOG, DoG) across RGB, HSV, YCbCr; physiological cues need long interactive videos, and video attacks can mimic them. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.14948)
- Ming et al. 2020: rPPG methods miss high-quality video replays; texture methods can be fooled by high-quality 3D masks; interactive methods struggle against DeepFake-based replays; no single method handles all attack types. — [PMC8321190](https://pmc.ncbi.nlm.nih.gov/articles/PMC8321190/)
- Competitions: the first face PAD competition (2011, print-attack database, 6 teams) and the second (2013, replay database, 8 teams). Best teams used texture and/or motion, with several reaching HTER 0.00%; hybrid texture+motion was best in 2013. — R&B PDF above
- Limitation motivating the next era: generalization; learned decisions are tailored to known attacks and "it is not clear how they perform for unknown attacks" (R&B 2017, Sec. 10); databases were small (R&B 2017); hand-crafted features "struggle to capture the most useful differences" (Yang et al. 2014, below).

**Era 2: Deep binary classification (approx. 2014-2017)**
- Yang, Lei, Li (arXiv Aug 2014), "Learn Convolutional Neural Network for Face Anti-Spoofing": supervised CNN features; reports an over 70% relative HTER decrease versus prior SOTA on CASIA and REPLAY-ATTACK, and suggests better cross-dataset generalization. — [arXiv 1408.5601](https://arxiv.org/abs/1408.5601)
- Yu et al.: "hybrid" (handcrafted+deep) came first, then end-to-end deep; they credit Yang et al. with the first end-to-end deep FAS method (8-layer shallow CNN). Binary cross-entropy remained the base supervision, with triplet/contrastive/focal extensions. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.14948)
- Limitation: Liu et al. 2018 argue that treating FAS as binary classification limits the ability to find useful spoofing cues and to generalize. — [arXiv 1803.11097](https://arxiv.org/abs/1803.11097)

**Era 3: Auxiliary / pixel-wise supervision (approx. 2018-2020)**
- Liu, Jourabloo, Liu, CVPR 2018, "Learning Deep Models for Face Anti-Spoofing: Binary or Auxiliary Supervision": CNN-RNN with pixel-level depth supervision plus sequence-level rPPG supervision, fused for the live/spoof decision; also a new database (SiW, 2018 per Yu Table I). — [arXiv 1803.11097](https://arxiv.org/abs/1803.11097)
- Yu et al., CVPR 2020, "Searching Central Difference Convolutional Networks for Face Anti-Spoofing" (CDCN/CDCN++): frame-level CDC combining intensity and gradient; 0.2% ACER on OULU-NPU Protocol 1; 6.5% HTER CASIA-MFSD to Replay-Attack. — [arXiv 2003.04092](https://arxiv.org/abs/2003.04092)
- Yu et al. taxonomy of pixel-wise supervision: pseudo depth (DepthNet, CDCN), binary masks, reflection maps, ternary maps, Fourier maps; plus generative supervision (spoof-noise, reconstruction error). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.14948)
- Limitations (Yu et al.): no single architecture/supervision is best across benchmarks (CDCN is good intra-dataset but weaker in multi-source cross-dataset tests); saturated intra-dataset benchmarks (ACER 0.4% vs 0.8% on OULU-NPU "might make slight difference"); black-box and privacy issues. — same

**Era 4: Domain generalization (DG) / domain adaptation / zero-shot unknown attacks (approx. 2019-2022 peak)**
- Yu et al.: DG is "a new hot spot in recent three years"; DG does not need target data (unlike DA). They credit Shao et al. (MADDG) with the first multi-adversarial shared feature space across source domains. Also covers unknown-attack detection via zero/few-shot and anomaly detection. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.14948)
- Shao, Lan, Li, Yuen, CVPR 2019, "Multi-Adversarial Discriminative Deep Domain Generalization for Face Presentation Attack Detection" (pp. 10023-10031): multi-adversarial DG, dual-force triplet mining, auxiliary depth supervision; four public datasets. — [CVF page](https://openaccess.thecvf.com/content_CVPR_2019/html/Shao_Multi-Adversarial_Discriminative_Deep_Domain_Generalization_for_Face_Presentation_Attack_Detection_CVPR_2019_paper.html) (via search summary)
- Liu, Stehouwer, Jourabloo, Liu, CVPR 2019 (oral), "Deep Tree Learning for Zero-shot Face Anti-Spoofing": earlier work covered only 1-2 attack types; expands to 13 attack types including 3D masks; releases SiW-M. — [arXiv 1904.02860](https://arxiv.org/abs/1904.02860)
- Yu et al. open issues: cross-domain tests cover few attack types; source-free adaptation gives limited gains ("1.9% HTER reduction on average"); calls for "domain- and type-aware open-set" protocols. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.14948)
- Ham et al. 2025 (IEEE Access) re-surveys DG/DA specifically, using leave-one-domain-out and OCIM, showing the area was still active in 2025. — [UI Scholar](https://scholar.ui.ac.id/en/publications/domain-generalization-and-domain-adaptation-approaches-for-face-a/)
- Limitation: CNN backbones trained on small datasets still overfit to dataset-specific cues (see Q4); this motivated large pre-trained backbones.

**Era 5: Vision transformers, CLIP and foundation / multimodal LLM models (approx. 2021-2025)**
- ViTranZFAS (IJCB 2021, transfer learning from a pre-trained ViT) appears in Yu et al.'s tables with 6.7 +/- 5.6% average EER on SiW-M, the lowest average in that table. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.14948)
- Srivatsan, Naseer, Nandakumar, ICCV 2023, "FLIP: Cross-domain Face Anti-spoofing with Language Guidance": initializing ViTs with CLIP weights improves generalization; aligns image features with natural-language class descriptions; better zero-shot transfer than five-shot adaptive ViTs. — [arXiv 2309.16649](https://arxiv.org/abs/2309.16649)
- Ozgur et al., WACV 2025 workshops, "FoundPAD: Foundation Models Reloaded for Face Presentation Attack Detection": LoRA-adapted foundation model; generalizes to unseen domains, competitive when trained on synthetic data. — [arXiv 2501.02892](https://arxiv.org/abs/2501.02892)
- Wang et al., AAAI 2025, "FaceShield: Explainable Face Anti-Spoofing with Multimodal Large Language Models": MLLM that classifies, names the attack type, explains reasoning and localizes attacked regions; datasets FaceShield-pre10K and FaceShield-sft45K; notes earlier methods treated FAS as classification with little explanation. — [arXiv 2505.09415](https://arxiv.org/abs/2505.09415)
- Huang et al. 2024 survey states it covers vision-language models and acoustic-based features (abstract-level, via search result text). — [Now Publishers](https://www.nowpublishers.com/article/Details/SIP-20240053)
- Limitation: the FaceShield authors' introduction (per search snippet) says existing methods are prone to overfitting on spurious correlations and lack strong extrapolation; compute cost of VLMs is raised by the 2026 benchmark above. — [FaceShield HTML](https://arxiv.org/html/2505.09415v1); [2604.19196](https://arxiv.org/html/2604.19196)

**Era 6: Unified physical + digital attack detection (approx. 2022-2025)**
- Kong et al. 2022/2023 survey frames the need for joint detection. — [arXiv 2209.14692](https://arxiv.org/abs/2209.14692)
- Fang et al., IJCAI 2024, "Unified Physical-Digital Face Attack Detection": UniAttackData with 1,800 subjects, 28,706 videos, 2 physical and 12 digital attack types, ID-consistent (each identity has the real face and all attacks); CLIP-based UniAttackDetection (Teacher-Student Prompts, Unified Knowledge Mining, Sample-Level Prompt Interaction). — [IJCAI](https://www.ijcai.org/proceedings/2024/83)
- Zou et al., arXiv Aug 2024, "La-SoftMoE CLIP for Unified Physical-Digital Face Attack Detection": mixture-of-experts CLIP; notes prior attempts to merge both attack types into one feature space are often impractical. — [arXiv 2408.12793](https://arxiv.org/abs/2408.12793)
- A CVPR 2024 "Unified Physical-Digital Attack Detection Challenge" built on UniAttackData exists (report not opened). — [search result summary](https://www.themoonlight.io/review/unified-physical-digital-attack-detection-challenge) (aggregator; treat as pointer only)
- Yu et al. already list as open issues that digital attacks (face swapping) were "largely unaddressed" in FAS and suggest a "generic/unified PAD" direction with large datasets of diverse physical adversarial attacks. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.14948)

### Inferences
- Rough era boundaries (my synthesis): Era 1 ~2004-2016; Era 2 ~2014-2017; Era 3 ~2018-2020; Era 4 ~2019-2022; Era 5 ~2021-2025; Era 6 ~2022-2025. Overlaps are real: Yang's CNN (2014) predates the dominant handcrafted LBP/color-texture literature's decline; CDCN (2020) and MADDG (2019) are simultaneous.
- Motivation chain: handcrafted -> unknown attacks/small data -> CNNs -> overfit to binary labels/dataset cues -> auxiliary supervision -> still poor cross-domain -> DG/zero-shot -> still overfitting on small data -> pre-trained VLM/foundation models -> separate physical and digital detectors -> unified detection.

### Gaps
- **[UNVERIFIED]** I did not fetch sources for these commonly cited milestones: Pan et al. 2007 blink detection; Bao et al. 2009 optical flow; de Freitas Pereira et al. LBP-TOP (R&B 2017 only references LBP-TOP in passing); Boulkenafet et al. 2016 color-texture (HSV/YCbCr); Li et al. 2016 / Liu et al. 2016 rPPG liveness; Atoum et al. 2017 two-stream depth; Jourabloo et al. 2018 spoof noise; SSDG/RFM and other DG variants; SSAN. Years for these should be treated as unconfirmed until checked.
- No source fetched for the first appearance of rPPG in face PAD (Yu et al. only list rPPG as a liveness cue without a date; R&B 2017 only suggests physiological signals as a promising future direction).
- I did not read the Huang 2024 and Xing 2025 taxonomies, so I cannot confirm how they define post-CNN eras.

---

## 3. How did attack types evolve?

### Takeaway
Attacks moved from 2D prints and screen replays (2010-2013 databases), to 3D masks (first public 3D mask database 2013, 17 subjects), to a broad range (SiW-M with 13 types, 2019: silicone, paper, makeup/cosmetics, partial/funny eyes, glasses, obfuscation, impersonation), then to adversarial physical attacks and digital manipulations (Deepfake, morphing). Kong et al. 2023 and UniAttackData 2024 formalize the physical-versus-digital split.

### Cited Findings
- ISO/IEC 30107-1 terminology as used by R&B 2017: presentation attack instrument (PAI), impostor versus concealer attacks, artificial (complete/partial) versus human-characteristic PAIs. Of nine system vulnerabilities, only the first (sensor) is the presentation attack. — [R&B 2017 PDF](https://christoph-busch.de/files/Raghavendra-FacePAD-survey-ACM-2017.pdf)
- R&B 2017 lists commonly used artifacts: laser-printed photo, inkjet-printed photo, electronic display of photo or video (e.g. iPad), 3D face mask, and makeup (Cunjian et al. 2017). 3D masks can be ordered from services such as thatsmyface.com; real case cited: a Hong Kong person boarded a plane to Canada in a silicone mask disguised as an older man (reported 2015). Challenging artifacts include aging, ethnicity variations and makeup. — same PDF
- R&B 2017 database list begins with NUAA (Tan et al. 2010; "first face presentation attack database made public", 15 subjects, printed photos), Yale-Recaptured (2011), and the 3D Mask Attack Database (Erdogmus & Marcel 2013; "first publicly available 3D mask database", 17 subjects). The survey says available databases are limited in subjects and attack types. — same PDF
- Yu et al. Table I dataset timeline: NUAA (2010), YALE_Recaptured (2011), CASIA-MFSD and REPLAY-ATTACK (2012), 3DMAD (2013), MSU-MFSD (2014); OULU-NPU (2017); Rose-Youtu, SiW (2018); SiW-M, CASIA-SURF, WMCA (2019); CelebA-Spoof, CASIA-SURF 3DMask, CeFA, HQ-WMCA (2020); HiFiMask, PADISI-Face (2021). Three trends: larger scale, more diverse attacks (SiW-M has 13 fine-grained types), and more modalities. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.14948) (dataset table as summarised by the fetch tool)
- Yu et al. attack taxonomy: 2D (print, including flat, wrapped and cut; replay), 3D masks (hard: paper, resin, plaster, plastic; soft: silicone, latex), whole versus partial (glasses, funny eyes, tattoos), impersonation versus obfuscation (makeup, occlusion), physical presentation versus digital manipulation. — same
- Adversarial: Yu et al. describe physical adversarial attacks (Adv-glasses, Adv-hat, Adv-makeup, Adv-sticker) and digital attacks (Deepfake, morphing via StyleGAN), noting that "large-scale digital attacks are easier to generate compared with high-cost presentation attacks". — same
- Liu et al. 2019: before SiW-M, work covered 1-2 attack types (print, replay); SiW-M expands to 13 including 3D masks. — [arXiv 1904.02860](https://arxiv.org/abs/1904.02860)
- Ming et al. 2020: unknown attacks and obfuscation attacks (makeup, occlusion) are less studied. — [PMC8321190](https://pmc.ncbi.nlm.nih.gov/articles/PMC8321190/)
- UniAttackData (2024): 2 physical + 12 digital attack types in one ID-consistent dataset. — [IJCAI](https://www.ijcai.org/proceedings/2024/83)
- FaceShield (2025) adds attack-type naming and spatial localization of attacked regions as tasks. — [arXiv 2505.09415](https://arxiv.org/abs/2505.09415)

### Inferences
- Order of appearance (supported by dataset years): print/replay (2010-2012) -> 3D mask (2013) -> multi-type/silicone/makeup/partial (2016-2019) -> large-scale multi-modal/high-fidelity masks (2020-2021, HiFiMask) -> adversarial and digital (2021-2024).

### Gaps
- "Flexiblemask" as a named attack: I did not find it in any fetched source; the generic "silicone" and "paper/resin/plaster/plastic" categories are verified in Yu et al. (the SiW-M columns in Yu's Table VI include Silicone, Paper, Makeup/Cosmetic, Funny Eyes, Glasses, Partial). Flexible-mask naming is **[UNVERIFIED]** (the fetch tool could not confirm which dataset introduces it).
- Dataset sizes for CelebA-Spoof (625,537 images, my background) and HiFiMask were not confirmed in fetched text. **[UNVERIFIED]**

---

## 4. Open problems identified by surveys (generalization, data scarcity, shortcut/bias)

### Takeaway
Across 2017-2025 surveys the same problems recur: generalization to unseen domains/attacks, limited and small datasets, unrealistic or saturated evaluation, narrow attack scope (physical only), and black-box/privacy issues. "Shortcut/bias" appears explicitly only as overfitting to dataset-specific or spurious cues; I found it stated in method papers more than surveys.

### Cited Findings
- R&B 2017 (Sec. 10): (a) generalization to unknown attacks and varying age, ethnicity, environment, artifact quality; suggests liveness features (blood flow, face veins, physiological signals) as promising; (b) performance reporting is hard to compare (HTER vs EER vs SFAR; slow convergence to ISO/IEC 30107-3 metrics); (c) interdependency of PAD and face recognition (PAD errors raise FNMR; need fusion; open-set watch-list); (d) databases are limited in subjects and attack types, so results are hard to make statistically significant. — [R&B 2017 PDF](https://christoph-busch.de/files/Raghavendra-FacePAD-survey-ACM-2017.pdf)
- Yu et al. 2022: (1) limited representation capacity of any single architecture; (2) saturated or unrealistic evaluation (ACER 0.4% vs 0.8% differences on OULU-NPU) and cross-domain tests with few attack types; (3) narrow scope: physical face attacks mainly, commodity/document spoofing and digital attacks largely unaddressed; (4) interpretability and privacy (training often needs stored source face data; source-free DA gives limited gain, 1.9% average HTER reduction); (5) directions: AutoML for temporal/multi-modal architectures, lightweight and transformer models for mobile, semi/unsupervised learning on daily unlabeled data, fusion of RGB and advanced sensors, a dynamic multi-modal framework, domain- and type-aware open-set protocols. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.14948)
- Ming et al. 2020: no method handles all attack types; liveness methods need multi-frame video (less user-friendly, harder in real time). — [PMC8321190](https://pmc.ncbi.nlm.nih.gov/articles/PMC8321190/)
- Kong et al. 2022/2023: joint physical and digital detection is unexplored in prior surveys. — [arXiv 2209.14692](https://arxiv.org/abs/2209.14692)
- Shortcut/bias evidence from method papers: Yang et al. 2014 report that networks trained on combined data show less bias between datasets (i.e., dataset bias was recognized early). — [arXiv 1408.5601](https://arxiv.org/abs/1408.5601); Liu et al. 2018 say binary supervision limits finding useful spoofing cues and generalization — [arXiv 1803.11097](https://arxiv.org/abs/1803.11097); FLIP states FAS "tends to generalize poorly to unseen spoof types, cameras, and environments" — [arXiv 2309.16649](https://arxiv.org/abs/2309.16649); FoundPAD says current PAD often generalizes poorly and requires large training datasets (the data-scarcity motivation behind synthetic-data training) — [arXiv 2501.02892](https://arxiv.org/abs/2501.02892); FaceShield says earlier methods give little explanation — [arXiv 2505.09415](https://arxiv.org/abs/2505.09415).

### Inferences
- Core unresolved theme across 8+ years: generalization. The persistent framing (R&B 2017 "unknown attacks" -> Yu 2022 "unseen domain/open-set" -> FLIP/FoundPAD 2023-2025 "unseen domains with less data") can anchor the section.
- Data scarcity and spurious-correlation overfitting are the common motivation for foundation-model and synthetic-data approaches.

### Gaps
- No fetched survey explicitly uses the words "shortcut learning" for FAS; this is an inference from overfitting statements. The FaceShield "spurious correlations" statement came from a search snippet, not a read of the paper text.
- Open-problem sections of Huang 2024, Xing 2025, Ham 2025 were not read.

---

## 5. Timeline-ready facts (year -> event -> source URL)

| Year | Event | Source |
|---|---|---|
| 2004 | Early frequency-domain face liveness: Li et al. use Fourier spectra to detect photo attacks (as described by R&B 2017) | https://christoph-busch.de/files/Raghavendra-FacePAD-survey-ACM-2017.pdf |
| 2008 | Blink-detection liveness (Kollreider et al., CRF-based) cited as an early hardware/interaction-style countermeasure | same PDF |
| 2010 | NUAA Imposter database (Tan et al.): first public face presentation attack database, 15 subjects, printed photos | same PDF |
| 2011 | First face PAD competition (print attack, 6 teams); first LBP-based face PAD (Maatta et al.) | same PDF |
| 2012 | CASIA-MFSD and REPLAY-ATTACK datasets (dates per Yu Table I); LBP variants evaluated on replay (Chingovska et al.) | https://ar5iv.labs.arxiv.org/html/2106.14948 ; R&B PDF |
| 2013 | 3D Mask Attack Database (3DMAD, 17 subjects), first public 3D-mask database; second PAD competition (replay, 8 teams; best = texture+motion hybrids) | R&B PDF |
| 2014 | Galbally, Marcel, Fierrez survey in IEEE Access (vol. 2, pp. 1530-1552) | https://doaj.org/article/74bd2ab10fb44d7f8ced17675598bcc3 |
| 2014 | Yang, Lei, Li: CNN for face anti-spoofing (arXiv Aug 2014), over 70% relative HTER reduction vs prior SOTA on CASIA/REPLAY-ATTACK | https://arxiv.org/abs/1408.5601 |
| 2015 | Moire-pattern and shape-deformation PAD (Patel et al.) on a 1,000-subject public set; Hong Kong silicone-mask border-crossing case reported | R&B PDF |
| 2017 | Ramachandra & Busch ACM CSUR survey (14 static PAD methods in a common framework; ISO/IEC 30107); OULU-NPU dataset | https://christoph-busch.de/files/Raghavendra-FacePAD-survey-ACM-2017.pdf ; https://ar5iv.labs.arxiv.org/html/2106.14948 |
| 2018 | Liu et al. CVPR 2018: auxiliary depth + rPPG supervision (CNN-RNN) replaces binary-only supervision; SiW dataset | https://arxiv.org/abs/1803.11097 |
| 2018 | Yu et al.: surveys "before 2018" mostly handcrafted; 2018-2020 surveys cover fewer than 50 deep methods | https://ar5iv.labs.arxiv.org/html/2106.14948 |
| 2019 | MADDG (Shao et al., CVPR 2019): multi-adversarial domain generalization with depth auxiliary | https://openaccess.thecvf.com/content_CVPR_2019/html/Shao_Multi-Adversarial_Discriminative_Deep_Domain_Generalization_for_Face_Presentation_Attack_Detection_CVPR_2019_paper.html |
| 2019 | Deep Tree Network + SiW-M: zero-shot FAS with 13 attack types incl. 3D masks (CVPR 2019 oral) | https://arxiv.org/abs/1904.02860 |
| 2020 | CDCN/CDCN++ (CVPR 2020): 0.2% ACER OULU-NPU P1; 6.5% HTER CASIA-MFSD to Replay-Attack | https://arxiv.org/abs/2003.04092 |
| 2020 | Ming et al. J. Imaging survey: 50+ RGB-only methods over two decades | https://pmc.ncbi.nlm.nih.gov/articles/PMC8321190/ |
| 2020-2021 | Larger/diverse datasets: CelebA-Spoof, CASIA-SURF 3DMask, CeFA, HQ-WMCA (2020); HiFiMask, PADISI-Face (2021) | https://ar5iv.labs.arxiv.org/html/2106.14948 |
| 2021 | Yu et al. arXiv survey (June 2021): first comprehensive deep-learning FAS review, 100+ methods, DG section; ViTranZFAS (IJCB'21) first ViT transfer approach in its tables | https://arxiv.org/abs/2106.14948 |
| 2021 | Hernandez-Ortega et al. handbook-chapter PAD introduction (arXiv Nov 2021) | https://arxiv.org/abs/2111.11794 |
| 2022 | Kong, Wang, Li survey: physical and digital face attacks, call for joint detection (arXiv Sep 2022) | https://arxiv.org/abs/2209.14692 |
| 2023 | Yu et al. published in IEEE TPAMI vol. 45(5), pp. 5609-5631 (online first 2022, DOI 10.1109/TPAMI.2022.3215850) | https://katalog.dhi-paris.fr/vufind/Record/NLM347753108/Description |
| 2023 | FLIP (ICCV 2023): CLIP-initialised ViTs + language guidance for cross-domain FAS | https://arxiv.org/abs/2309.16649 |
| 2024 | UniAttackData + UniAttackDetection (IJCAI 2024): 1,800 subjects, 28,706 videos, 2 physical + 12 digital attack types | https://www.ijcai.org/proceedings/2024/83 |
| 2024 | La-SoftMoE CLIP for unified physical-digital attack detection (arXiv Aug 2024) | https://arxiv.org/abs/2408.12793 |
| 2024 | Huang et al. APSIPA Trans. SIP survey (9 Dec 2024), two-class vs one-class, VLM and acoustic coverage (abstract-level) | https://www.nowpublishers.com/article/Details/SIP-20240053 |
| 2025 | FoundPAD (WACV 2025 workshops): LoRA-adapted foundation model for PAD, strong with synthetic training data | https://arxiv.org/abs/2501.02892 |
| 2025 | FaceShield (AAAI 2025): MLLM for classification + attack type + reasoning + localization | https://arxiv.org/abs/2505.09415 |
| 2025 | Xing et al., Applied Sciences 15(12):6891 (18 Jun 2025) comprehensive DL FAS survey; Ham et al., IEEE Access 13, DG/DA survey | https://www.mdpi.com/2076-3417/15/12/6891 ; https://scholar.ui.ac.id/en/publications/domain-generalization-and-domain-adaptation-approaches-for-face-a/ |

### Inferences (for the infographic)
- Suggested lane structure: Surveys lane (2014, 2017, 2020, 2022/2023, 2024, 2025); Methods lane (eras 1-6); Datasets/Attacks lane (NUAA 2010 -> 3DMAD 2013 -> OULU-NPU 2017 -> SiW-M 2019 -> UniAttackData 2024).
- Era-label years are synthesis; dated anchors above are the verifiable points.

### Gaps
- Items tagged [UNVERIFIED] in Q2 and Q3 should be omitted or flagged if placed on the timeline.
- Foundation-model era has no survey anchor through 2025; the timeline should anchor it on FLIP (2023), FoundPAD and FaceShield (2025), and the unified-attack dataset (2024) instead.
