# Face Anti-Spoofing (FAS) History 2009-2025: Datasets, Attack Types, Competitions, Standards, Real-World Drivers

Method note: numbers below were taken from fetched pages or search-result excerpts. "Verified" means two sources agree or a primary page states it. "Single-source" means only one secondary source. Where sources conflict, the conflict is shown. The Yu et al. TPAMI survey (arXiv 2106.14948) was read via ar5iv, Table I only (first 100k characters).

## 1. Dataset facts (year, venue, #subjects, #videos/images, attack types, capture conditions)

### Takeaway
Datasets grew from 15 subjects / ~12.6k still images (NUAA, 2010) to hundreds of thousands of images (CelebA-Spoof 2020: 625,537 images, 10,177 subjects; WFAS 2023: ~1.38M images) and from 2 attack types (print, replay) to 13 (SiW-M), 14 physical+digital (UniAttackData 2024) and 54 attack variants (UniAttackData+ 2025). Several counts differ by source (OULU-NPU, UniAttackData, WFAS, SiW-M); see the conflict notes.

### Cited Findings

Early 2D print/replay datasets
- NUAA (Tan et al., ECCV 2010): printed-photo attacks only; 15 subjects; 5,105 live / 7,509 spoof images (still images, webcam, three sessions with different environment and illumination). Survey Table I gives year 2010, 15 subjects, 5105/7509 images, print flat/wrapped — [Yu et al. survey (ar5iv)](https://ar5iv.labs.arxiv.org/html/2106.14948); venue ECCV 2010, pp. 504-517 — [dblp](https://dblp.org/rec/conf/eccv/TanLLJ10.html). The 15-subject / three-session description was also in a secondary source surfaced by search (see [mlanthology](https://mlanthology.org/eccv/2010/tan2010eccv-face/) for the paper record).
- Print-Attack (Idiap, 2011): 200 real-access videos + 200 attack videos, 50 identities; attacks are hand-held or fixed (wall-mounted) prints. Used in the IJCB 2011 competition — [Chakka et al., IJCB 2011](https://www.idiap.ch/~aanjos/papers/ijcb-2011.pdf). The dataset paper itself (Anjos and Marcel, IJCB 2011) was not fetched; year 2011 is inferred from the competition.
- CASIA-FASD (a.k.a. CASIA-MFSD; Zhang et al., ICB 2012): 50 subjects, 12 videos each (3 genuine + 9 fake) = 600 clips; attacks are warped photo, cut photo (eye-cut), video replay; three imaging qualities (low, normal, high) — [Deep Tree Learning / SiW-M paper Table 1 and related search excerpts](https://ar5iv.labs.arxiv.org/html/1904.02860). Survey Table I: 150 live / 450 spoof videos, 7 scenarios, 3 qualities — [survey](https://ar5iv.labs.arxiv.org/html/2106.14948).
- Replay-Attack (Chingovska, Anjos, Marcel, BIOSIG 2012): 50 clients, 1,200 videos (survey: 200 real / 1,000 attack), attacks are print, mobile-phone replay and tablet (high-def) replay, controlled vs. adverse lighting, hand-held vs. fixed. Counts verified in [survey](https://ar5iv.labs.arxiv.org/html/2106.14948) and [SiW-M paper Table 1](https://ar5iv.labs.arxiv.org/html/1904.02860). Venue (BIOSIG 2012) from the Idiap paper listing [biosig-2012.pdf](https://www.idiap.ch/~aanjos/papers/biosig-2012.pdf) (page itself not fetchable; venue taken from search result title/URL).
- MSU-MFSD (Wen, Han, Jain, IEEE TIFS vol. 10 no. 4, April 2015): 35 subjects, 70 live / 210 attack videos (= 280 videos) per the survey; two capture devices (Google Nexus 5 and MacBook Air); attacks: printed photo, iPhone 5S replay, iPad Air replay — counts [survey](https://ar5iv.labs.arxiv.org/html/2106.14948); venue, devices, attacks [IEEE/SearchResult record](https://ieeexplore.ieee.org/document/7031384). Conflict on year: survey lists 2014; TIFS issue date is April 2015. Use "2014/2015" or state "TIFS 2015".

Mobile / in-the-wild scale-up
- OULU-NPU (Boulkenafet et al., IEEE FG 2017, pp. 612-618): 55 subjects, 4,950 real and attack videos from front cameras of six mobile devices, three sessions with different lighting and backgrounds, print (2 printers) and replay (2 displays) attacks; subject-disjoint train/dev/test — [dblp](https://dblp.uni-trier.de/rec/conf/fgr/BoulkenafetKLFH17.html), [NWPU record](https://pure.nwpu.edu.cn/en/publications/oulu-npu-a-mobile-face-presentation-attack-database-with-real-wor/), [Idiap bob docs](https://www.idiap.ch/software/bob/docs/bob/bob.db.oulunpu/stable/). CONFLICT: the survey lists 720/2,880 videos (=3,600) and the SiW-M paper lists 5,940 videos; 4,950 is the figure from the database-description sources. Use 4,950.
- SiW (Liu, Jourabloo, Liu, CVPR 2018): 165 subjects, 4,620 videos in the later comparison table (survey: 1,320 live / 3,300 spoof = 4,620; SiW-M paper: 4,620), 4 sessions varying distance, pose, illumination, expression; print (flat, wrapped) and replay (phone, tablet, monitor) — [SiW-M paper Table 1](https://ar5iv.labs.arxiv.org/html/1904.02860), [survey](https://ar5iv.labs.arxiv.org/html/2106.14948), [MSU SiW page](https://cvlab.cse.msu.edu/siw-spoof-in-the-wild-database.html), [CVPR open access](https://openaccess.thecvf.com/content_cvpr_2018/html/Liu_Learning_Deep_Models_CVPR_2018_paper.html). (An initially suspected 4,478-video figure did not appear in any source.)
- SiW-M (Liu, Jourabloo, Liu, CVPR 2019 oral, "Deep Tree Learning for Zero-shot Face Anti-Spoofing"): 493 subjects, 660 live + 968 spoof videos (paper text sums to 1,628; its own Table 1 says 1,630, so 2-video inconsistency within the source), 13 spoof types: Replay 1, Print 1, Mask 5 (half, silicone, transparent, paper, mannequin), Makeup 3 (obfuscation, impersonation, cosmetic), Partial 3 (funny-eye glasses, paper glasses, partial paper); 5-7 s videos — [ar5iv 1904.02860](https://ar5iv.labs.arxiv.org/html/1904.02860), [arXiv abs](https://arxiv.org/abs/1904.02860).
- CASIA-SURF (Zhang et al., CVPR 2019; journal extension in IEEE T-BIOM, arXiv 1908.10654): 1,000 subjects, 21,000 videos, RGB/Depth/IR modalities (survey: 3,000 live / 18,000 spoof; print flat/wrapped/cut) — [arXiv 1908.10654](https://arxiv.org/abs/1908.10654), [survey](https://ar5iv.labs.arxiv.org/html/2106.14948), [challenge page](https://sites.google.com/view/face-anti-spoofing-challenge/welcome/challengecvpr2019).
- WMCA (Idiap, 2019): 72 subjects, 347 live / 1,332 attack videos; VIS, depth, NIR, thermal; attacks print, tablet replay, glasses (partial), plastic/silicone/paper/mannequin masks; 6 sessions — [survey](https://ar5iv.labs.arxiv.org/html/2106.14948). Single-source (survey only).
- CASIA-SURF CeFA (Liu et al., arXiv 2003.05136, March 2020; later published): 1,607 subjects, 3 ethnicities (African, East Asian, Central Asian), RGB/depth/IR, 2D+3D attacks — [arXiv 2003.05136](https://arxiv.org/abs/2003.05136). Survey lists 6,300 live / 27,900 attack videos (= 34,200 total) with print, replay, 3D print and silica-gel masks, indoor and outdoor — [survey](https://ar5iv.labs.arxiv.org/html/2106.14948). Video count single-source. The arXiv abstract page did not state the video count or venue.
- CelebA-Spoof (Zhang et al., ECCV 2020): 625,537 images from 10,177 subjects, 10 spoof-type annotations, 40 CelebA attributes, 4 illumination conditions, indoor and outdoor; survey split 156,384 live / 469,153 spoof (sum = 625,537, consistent) — [arXiv 2007.12342](https://arxiv.org/abs/2007.12342), [survey](https://ar5iv.labs.arxiv.org/html/2106.14948).
- HQ-WMCA (Heusch et al. / Mostaani et al., Idiap, 2020; published in IEEE T-BIOM 2020 as "Deep Models and Shortwave Infrared Information to Detect Face Presentation Attacks"): 51 participants; 2,904 recordings = 555 bonafide + 2,349 attacks; channels colour, depth, thermal, NIR, SWIR; attacks include laser/inkjet print, tablet/phone replay, plastic/silicone/paper/mannequin masks, makeup, partial (glasses); extends WMCA — [Idiap dataset page record via search](https://www.idiap.ch/dataset/hq-wmca), [arXiv 2009.09703](https://arxiv.org/pdf/2009.09703), [survey](https://ar5iv.labs.arxiv.org/html/2106.14948). Full release is 3.4 TB (Idiap/Zenodo, license restricted).
- 3DMAD (2013): 17 subjects, 170 real / 85 mask videos (255 total), VIS+depth, 3 sessions, 2-week interval; paper and hard-resin masks — [survey](https://ar5iv.labs.arxiv.org/html/2106.14948). Single-source.
- CASIA-SURF 3DMask (2020): 48 subjects, 288 live / 864 mask videos — [survey](https://ar5iv.labs.arxiv.org/html/2106.14948). Single-source.
- HiFiMask (CASIA-SURF HiFiMask; Liu et al., arXiv 2104.06148, April 2021): 54,600 videos, 75 subjects, 225 realistic masks, 7 new sensors; survey: 13,650 live / 40,950 mask videos, 6 lighting conditions, 6 scenes, transparent/plaster/resin masks — [arXiv 2104.06148](https://arxiv.org/abs/2104.06148), [survey](https://ar5iv.labs.arxiv.org/html/2106.14948).
- WFAS (Wild Face Anti-Spoofing; Wang et al., CVPR 2023 Workshops "Wild Face Anti-Spoofing Challenge 2023: Benchmark and Results", arXiv 2304.05753, CVPRW pp. 6380-6391): abstract reports 853,729 spoof images from 321,751 spoof subjects and 529,571 live images from 148,169 live subjects, 17 presentation-attack types (2D and 3D), live faces collected from the internet under Creative Commons. A comparison table inside the PDF gives different totals (469,920 subjects / 1,383,300 images) — these equal the abstract sums (321,751+148,169 = 469,920; 853,729+529,571 = 1,383,300), so there is no real conflict: abstract numbers are separate live/spoof counts, the table is the combined total — [arXiv 2304.05753](https://arxiv.org/pdf/2304.05753), [mlanthology record](https://mlanthology.org/cvprw/2023/wang2023cvprw-wild). Note: the task brief lists WFAS as "(2023)", confirmed.
- SuHiFiMask (Fang et al., "Surveillance Face Anti-spoofing", arXiv 2301.00975, Jan 2023; journal version IEEE TIFS, DOI 10.1109/tifs.2023.3337970 per search results): 101 subjects, 10,195 videos, 7 surveillance cameras, 40 surveillance scenes, 232 3D high-fidelity masks, 200 2D attacks (posters, portraits, screens) and 2 adversarial attacks (as reported in search excerpts) — [arXiv 2301.00975](https://arxiv.org/pdf/2301.00975), [challenge paper arXiv 2304.07580](https://arxiv.org/pdf/2304.07580). The "232 + 200 + 2" attack breakdown is single-source (search summary), not directly read in the paper.
- UniAttackData (Fang et al., IJCAI 2024, "Unified Physical-Digital Face Attack Detection", arXiv 2401.17699): 1,800 subjects (extends CASIA-SURF CeFA, 3 ethnicities), 2 physical + 12 digital attack types; IJCAI version says 28,706 videos, arXiv v1 says 29,706 (CONFLICT; IJCAI text is probably the corrected one but unconfirmed). Claimed to be the first unified physical-digital attack set with guaranteed ID consistency — [IJCAI proceedings](https://www.ijcai.org/proceedings/2024/0083.pdf), [arXiv 2401.17699](https://arxiv.org/abs/2401.17699v1).
- UniAttackData+ (ICCV 2025 Workshop FAS2025 challenge): 54 attack types (14 physical + 40 digital variants), 679,097 forged videos — [CVF open access](https://openaccess.thecvf.com/content/ICCV2025W/FAS2025/html/Ma_UniAttackData_Unified_Physical-Digital_Attack_Detection_Challenge_ICCVW_2025_paper.html) (figures from search excerpt; page not fully read).

Protocol membership
- OCIM protocol = leave-one-domain-out over OULU-NPU (O), CASIA-MFSD (C), Idiap Replay-Attack (I), MSU-MFSD (M); metrics HTER and AUC. The four-dataset setup was confirmed in a follow-up paper ([PMC11047124](https://pmc.ncbi.nlm.nih.gov/articles/PMC11047124), [VLAD-VSA arXiv 2202.10301](https://arxiv.org/pdf/2202.10301)); the original multi-domain protocol is MADDG (Shao et al., CVPR 2019, pp. 10023-10031) — [CVF open access](https://openaccess.thecvf.com/content_CVPR_2019/html/Shao_Multi-Adversarial_Discriminative_Deep_Domain_Generalization_for_Face_Presentation_Attack_Detection_CVPR_2019_paper.html). The literal letter naming "OCIM" was not found in the retrieved pages (inference from the dataset initials).
- HQ-WMCA is NOT part of OCIM. In the literature it is used in separate, attack-type-generalisation or multi-spectral protocols (a 2025 paper uses WMCA + SiW-Mv2 with leave-one-attack-out) — [arXiv 2505.03611](https://arxiv.org/pdf/2505.03611).

### Inferences
- Growth in scale is very non-linear: videos per dataset were ~10^2-10^3 until 2017, 10^4 for CASIA-SURF/HiFiMask/SuHiFiMask/UniAttackData (2019-2024), and ~10^6 images for WFAS (2023). Subjects jumped from 15-55 (2010-2017) to 165-493 (2018-2019), 1,000+ (CASIA-SURF 2019, CeFA 2020, UniAttackData 2024) and 10^5 (WFAS, crawled).
- The WACV 2025 paper's five-dataset list (OULU-NPU, CASIA-MFSD, Replay-Attack, MSU-MFSD, HQ-WMCA) mixes four RGB-video 2D datasets from 2012-2017 (OCIM) with one multi-channel mask/makeup dataset from 2020, so it covers a 2010-2020 span only; datasets beyond 2020 (CelebA-Spoof, WFAS, SuHiFiMask, UniAttackData) are outside its evaluation, which is a good point for a context-section infographic.

### Gaps
- The specific WACV 2025 paper could not be identified from search; the dataset list is taken from the assignment, not verified against the paper.
- Print-Attack dataset paper (Anjos and Marcel, IJCB 2011) not fetched; Replay-Attack/Idiap pages were unreachable (connection refused), so some Replay-Attack details (lighting, fixed vs hand-held, resolution) are from search excerpts only.
- CeFA video count, WMCA, 3DMAD, CASIA-SURF 3DMask numbers rely on the survey table alone; MSU-MFSD year conflict (2014 vs 2015).
- Full survey text beyond Table I (first 100k chars of 196k) was not read.
- Exact SiW-Mv2 (2022) numbers not researched.

## 2. Attack-type evolution

### Takeaway
Dataset content shows a clear sequence: printed photos (2010) -> print + replay (2011-12) -> cut/warped photo (2012) -> 3D masks (3DMAD 2013; WMCA/HQ-WMCA, SiW-M 2019-20) -> makeup and partial attacks (SiW-M 2019, HQ-WMCA 2020) -> high-fidelity masks and surveillance/adversarial attacks (HiFiMask 2021, SuHiFiMask 2023) -> unified physical + digital (deepfake-type) attacks (UniAttackData 2024, UniAttackData+ 2025).

### Cited Findings
- NUAA 2010 contained only printed photos (flat and wrapped) — [survey](https://ar5iv.labs.arxiv.org/html/2106.14948).
- CASIA-FASD (2012) was described as the first database with three attack types: warped photo, cut photo (eye cutouts), and video replay — [ICB 2013 competition paper listing](https://www.idiap.ch/~aanjos/papers/icb-2013-3.pdf).
- Replay-Attack (2012) added phone and tablet replay to print — [survey](https://ar5iv.labs.arxiv.org/html/2106.14948).
- 3DMAD (2013): paper and hard-resin masks, 17 subjects — [survey](https://ar5iv.labs.arxiv.org/html/2106.14948).
- SiW-M (2019) is described as the first database with diverse spoof attacks; 13 types incl. silicone, paper, transparent, half and mannequin masks, three makeup types (obfuscation, impersonation, cosmetic) and three partial attacks — [arXiv 1904.02860](https://arxiv.org/abs/1904.02860), [ar5iv](https://ar5iv.labs.arxiv.org/html/1904.02860).
- HQ-WMCA (2020) adds makeup/partial and SWIR/thermal channels for mask detection — [survey](https://ar5iv.labs.arxiv.org/html/2106.14948).
- HiFiMask (2021): transparent, plaster, resin masks from 225 realistic masks — [arXiv 2104.06148](https://arxiv.org/abs/2104.06148).
- SuHiFiMask (2023) includes two adversarial attacks alongside 3D masks and 2D attacks (single-source) — [search excerpt on arXiv 2301.00975](https://arxiv.org/pdf/2301.00975).
- UniAttackData (2024) combines 2 physical and 12 digital attacks on the same 1,800 identities — [IJCAI 2024](https://www.ijcai.org/proceedings/2024/0083.pdf).

### Inferences
- "Flexible mask" is not a labelled category in anything retrieved; silicone masks (SiW-M, WMCA, HQ-WMCA, CeFA silica gel) are the nearest flexible-material class. Avoid claiming "flexible mask" in the infographic unless verified separately.

### Gaps
- Tattoo attacks: no dataset or source found.
- Which digital attack types (e.g., face swap, attribute editing) are in UniAttackData's 12 digital attacks was not retrieved.

## 3. Competitions and standards

### Takeaway
Competitions ran in 2011 (6 teams, Print-Attack), 2013 (8 teams, Replay-Attack), 2017 (OULU-NPU, 13 teams), 2019 (ChaLearn CASIA-SURF, >300 teams in development, 13 finalists), then 2023 (WFAS and SuHiFiMask challenges) and 2025 (UniAttackData+ at ICCV workshop). ISO/IEC 30107-3 was published in August/September 2017 and withdrawn in 2023 after being replaced by a 2023 edition.

### Cited Findings
- IJCB 2011 "Competition on counter measures to 2-D facial spoofing attacks" (Chakka, Anjos, Marcel et al.): six university teams, Print-Attack database (200 real + 200 attack videos, 50 identities), most methods combined motion, texture, liveness; DOI 10.1109/IJCB.2011.6117509 — [paper](https://www.idiap.ch/~aanjos/papers/ijcb-2011.pdf).
- ICB 2013 "2nd competition on counter measures to 2D face spoofing attacks" (Chingovska et al.): eight teams, evaluated on Replay-Attack; DOI 10.1109/ICB.2013.6613026 — [paper](https://www.idiap.ch/~aanjos/papers/icb-2013-3.pdf), [Idiap record](https://publications.idiap.ch/publications/show/2572).
- IJCB 2017 "A competition on generalized software-based face presentation attack detection in mobile scenarios" on OULU-NPU: thirteen teams from academia and industry — [urn.fi record](https://urn.fi/URN:NBN:fi-fe2019091228006) (team count from search summary; the Idiap PDF was fetched in search results but not readable in a fetch call). Metrics used on OULU-NPU: APCER, BPCER, ACER — [bob docs / survey context](https://www.idiap.ch/software/bob/docs/bob/bob.db.oulunpu/stable/).
- ChaLearn LAP Multi-modal Face Anti-spoofing Attack Detection Challenge at CVPR 2019 (CASIA-SURF): more than 300 teams in development phase, 13 teams in the final round; workshop held 17 June 2019 — [challenge page](https://sites.google.com/view/face-anti-spoofing-challenge/welcome/challengecvpr2019), [ChaLearn page](https://chalearnlap.cvc.uab.cat/challenge/33/description/).
- Wild Face Anti-Spoofing Challenge 2023 (CVPR 2023 workshop) with the WFAS dataset — [arXiv 2304.05753](https://arxiv.org/pdf/2304.05753).
- Surveillance Face Presentation Attack Detection Challenge (SuHiFiMask-based, 2023) — [arXiv 2304.07580](https://arxiv.org/pdf/2304.07580).
- UniAttackData+ Unified Physical-Digital Attack Detection Challenge, ICCV 2025 workshop FAS2025 — [CVF](https://openaccess.thecvf.com/content/ICCV2025W/FAS2025/html/Ma_UniAttackData_Unified_Physical-Digital_Attack_Detection_Challenge_ICCVW_2025_paper.html).
- ISO/IEC 30107-3:2017 "Biometric presentation attack detection - Part 3: Testing and reporting": IEC webstore lists publication date 2017-08-23 (iTeh: 22 Aug; GlobalSpec: 1 Sept; cover says "First edition 2017-09"); status withdrawn 2023-01-10, revised by ISO/IEC 30107-3:2023 — [IEC webstore](https://webstore.iec.ch/en/publication/61358), [iTeh](https://standards.iteh.ai/catalog/standards/iso/757bc955-79b7-4f92-ba6d-b0b887c9840c/iso-iec-30107-3-2017).
- ISO/IEC 30107-1:2016 is the framework/taxonomy part (defines presentation attack instrument, PAI); EVS lists it as withdrawn from 10 August 2023; the exact 2016 publication month was not verified — [Busch PAD slides](https://christoph-busch.de/files/Busch-PAD-240701.pdf), [EVS](https://www.evs.ee/en/iso-iec-30107-3-2017).
- APCER = proportion of attack presentations wrongly accepted; BPCER = proportion of bona fide presentations wrongly rejected; ACER = average of the two (ACER definition is from the OULU-NPU protocols, standard practice; not directly quoted from a fetched page); BPCER at fixed APCER 5% is commonly written BPCER20 — [vendor/summary sources](https://www.vusecurity.com/en/glossary/iso-iec-30107-3), [Busch slides](https://christoph-busch.de/files/Busch-PAD-240701.pdf).
- Not mentioned in retrieved sources: LivDet-Face (liveness competitions are mainly fingerprint/iris); not researched.

### Inferences
- Competition datasets track dataset eras: print (2011), print+replay (2013), mobile devices (2017), multi-modal (2019), in-the-wild/surveillance (2023), unified physical-digital (2025).
- CAUTION for the infographic: the task brief's "2017 PAD standard" is Part 3 (ISO/IEC 30107-3:2017), now superseded by the 2023 edition; do not describe it as current.

### Gaps
- ISO.org pages returned HTTP 403; 30107-1 exact date not confirmed; LivDet and ICB/IJCB competitions after 2019 (e.g., 2020-2022 CVPR/ICCV/ECCV workshop series) not individually verified.
- Direct figures (winner scores) for competitions not retrieved.

## 4. Real-world drivers and incidents

### Takeaway
Two incidents are well sourced: the Nov 2017 Bkav mask claim against iPhone X Face ID (proof-of-concept, contested) and the 2021 Chinese tax-invoice fraud using photos turned into videos to defeat a government facial-recognition check (~$76-77 million). Deepfake injection attacks on eKYC are documented mostly by vendor reports; only the MITRE ATLAS/iProov case study is treated as semi-primary.

### Cited Findings
- Bkav (Vietnam), November 2017: claimed to unlock iPhone X Face ID with a mask built from 3D-printed plastic, silicone nose, paper-cut eyes/lips and makeup, cost about $150; began after receiving the phone on 5 Nov and took under a week; the demo video was criticised as incomplete and experts doubted real-world practicality — [Sophos](https://news.sophos.com/en-us/2017/11/16/apples-face-id-security-fooled-by-simple-face-mask/), [TechRadar](https://techradar.com/news/researchers-are-claiming-a-cheap-mask-can-fool-iphone-x-face-id), [Phys.org](https://phys.org/news/2017-11-company-mask-id-iphone.pdf).
- China tax-system fraud (reported March 2021 by SCMP; prosecution announced by Shanghai authorities in January 2021 per secondary reports): two people used purchased facial images to create synthetic identities / short videos to fool a government identity check, set up a shell company issuing fake VAT invoices worth about 500 million yuan (~US$76.2 million; some sources round to $77 million); scheme began 2018 — [SCMP](https://www.scmp.com/tech/tech-trends/article/3127645/chinese-government-run-facial-recognition-system-hacked-tax), [The Register](https://www.theregister.com/2021/03/31/tax_scammers_fool_ai_facial_recognition), [Biometric Update](https://www.biometricupdate.com/202103/hackers-spoofed-biometric-authentication-videos-to-steal-millions-in-china), [MITRE ATLAS summary](https://www.startupdefense.io/mitre-atlas-case-studies/aml-cs0004-camera-hijack-attack-on-facial-recognition-system). Dollar figure varies 76.2 vs 77 million across outlets; Caixin not found in results. The phrase "deepfake" is used by some outlets; other outlets describe photo-to-video animation / camera hijack.
- Deepfake / injection attacks on KYC: MITRE ATLAS case AML.CS0033 "Live Deepfake Image Injection to Evade Mobile KYC Verification" (iProov red team, Oct 2024) found passive and active liveness evaded; Entrust reported a deepfake attempt about every five minutes in 2024 — [Infosecurity Magazine](https://www.infosecurity-magazine.com/news/deepfake-identity-attack-every/). Other statistics (e.g., 783% injection growth, Sumsub tenfold) came from vendor blogs and were not verified; do not use them as facts.
- CEN/TS 18099 and the forthcoming ISO 25456 are cited by a vendor blog as separate injection-attack-detection standards (unverified) — [Signzy blog](https://www.signzy.com/blogs/liveness-detection-deepfake-injection-attacks).

### Inferences
- The shift from 2017 (physical masks) to 2021-2024 (photo-to-video, injection, deepfake) parallels the dataset shift to UniAttackData (digital + physical).

### Gaps
- Adoption numbers for face unlock / mobile payment / eKYC (e.g., Face ID launch Nov 2017, Alipay face pay) were not searched or sourced; no fetched source for the "adoption" driver beyond the incidents above.
- The exact date of the Shanghai prosecution announcement and a primary Chinese-language source were not found.

## Timeline-ready facts

| year | item | key number | source URL |
|---|---|---|---|
| 2010 | NUAA Photograph Imposter DB (ECCV) | 15 subjects; 5,105 live + 7,509 spoof images; print only | https://ar5iv.labs.arxiv.org/html/2106.14948 |
| 2011 | Print-Attack DB + IJCB 2011 competition | 50 identities; 200 real + 200 attack videos; 6 teams | https://www.idiap.ch/~aanjos/papers/ijcb-2011.pdf |
| 2012 | CASIA-FASD (ICB) | 50 subjects; 600 videos; print/cut/replay; 3 image qualities | https://ar5iv.labs.arxiv.org/html/1904.02860 |
| 2012 | Replay-Attack (BIOSIG) | 50 clients; 1,200 videos; print + phone/tablet replay | https://ar5iv.labs.arxiv.org/html/1904.02860 |
| 2013 | 3DMAD (first 3D mask DB, per survey list) | 17 subjects; 255 videos; paper and hard-resin masks | https://ar5iv.labs.arxiv.org/html/2106.14948 |
| 2013 | ICB 2013 2nd competition (Replay-Attack) | 8 teams | https://www.idiap.ch/~aanjos/papers/icb-2013-3.pdf |
| 2015 | MSU-MFSD (TIFS; survey lists 2014) | 35 subjects; 280 videos (70 live/210 attack); 2 devices | https://ar5iv.labs.arxiv.org/html/2106.14948 |
| 2017 | OULU-NPU (FG) | 55 subjects; 4,950 videos; 6 phones; 3 sessions; print + replay | https://www.idiap.ch/software/bob/docs/bob/bob.db.oulunpu/stable/ |
| 2017 | OULU-NPU IJCB competition | 13 teams | https://urn.fi/URN:NBN:fi-fe2019091228006 |
| 2017 | ISO/IEC 30107-3 published (withdrawn 2023-01-10, replaced by 2023 ed.) | published 2017-08-23 (IEC) | https://webstore.iec.ch/en/publication/61358 |
| 2017 | Bkav iPhone X Face ID mask claim | ~$150 mask; Nov 2017; proof-of-concept, contested | https://news.sophos.com/en-us/2017/11/16/apples-face-id-security-fooled-by-simple-face-mask/ |
| 2018 | SiW (CVPR) | 165 subjects; 4,620 videos; 4 sessions; print + replay | https://ar5iv.labs.arxiv.org/html/1904.02860 |
| 2019 | SiW-M (CVPR) | 493 subjects; 660 live + 968 spoof videos; 13 attack types | https://ar5iv.labs.arxiv.org/html/1904.02860 |
| 2019 | CASIA-SURF (CVPR) | 1,000 subjects; 21,000 videos; RGB/Depth/IR | https://arxiv.org/abs/1908.10654 |
| 2019 | ChaLearn CASIA-SURF challenge (CVPR workshop) | >300 dev teams; 13 finalists | https://sites.google.com/view/face-anti-spoofing-challenge/welcome/challengecvpr2019 |
| 2019 | WMCA (Idiap; survey year) | 72 subjects; 1,332 attack + 347 live videos | https://ar5iv.labs.arxiv.org/html/2106.14948 |
| 2019 | MADDG / OCIM-style DG protocol (CVPR) | 4 datasets: OULU-NPU, CASIA-MFSD, Replay-Attack, MSU-MFSD | https://openaccess.thecvf.com/content_CVPR_2019/html/Shao_Multi-Adversarial_Discriminative_Deep_Domain_Generalization_for_Face_Presentation_Attack_Detection_CVPR_2019_paper.html |
| 2020 | CelebA-Spoof (ECCV) | 625,537 images; 10,177 subjects; 10 spoof types | https://arxiv.org/abs/2007.12342 |
| 2020 | CASIA-SURF CeFA (arXiv Mar 2020) | 1,607 subjects; 3 ethnicities; 2D+3D attacks (34,200 videos single-source) | https://arxiv.org/abs/2003.05136 |
| 2020 | HQ-WMCA (Idiap / T-BIOM) | 51 participants; 2,904 recordings (555 bonafide + 2,349 attack); 5 channels | https://arxiv.org/pdf/2009.09703 |
| 2021 | HiFiMask (arXiv Apr 2021) | 75 subjects; 54,600 videos; 225 masks; 7 sensors | https://arxiv.org/abs/2104.06148 |
| 2021 | China tax-invoice facial-recognition fraud (reported Mar 2021) | ~500M yuan (~$76.2M; some say $77M) | https://www.scmp.com/tech/tech-trends/article/3127645/chinese-government-run-facial-recognition-system-hacked-tax |
| 2023 | WFAS + WFAS Challenge (CVPRW) | 853,729 spoof + 529,571 live images; 469,920 subjects; 17 attack types | https://arxiv.org/pdf/2304.05753 |
| 2023 | SuHiFiMask (arXiv Jan 2023; TIFS) | 101 subjects; 10,195 videos; 7 cameras; 40 scenes | https://arxiv.org/pdf/2301.00975 |
| 2023 | ISO/IEC 30107-3:2023 replaces 2017 edition | withdrawal of 2017 ed. 2023-01-10 | https://webstore.iec.ch/en/publication/61358 |
| 2024 | UniAttackData (IJCAI) | 1,800 subjects; 2 physical + 12 digital attacks; 28,706 videos (arXiv v1: 29,706) | https://www.ijcai.org/proceedings/2024/0083.pdf |
| 2024 | iProov red team: live deepfake injection vs mobile KYC (MITRE ATLAS AML.CS0033) | passive and active liveness evaded | https://www.infosecurity-magazine.com/news/deepfake-identity-attack-every/ |
| 2025 | UniAttackData+ (ICCV 2025 workshop challenge) | 54 attack types (14 physical + 40 digital); 679,097 videos | https://openaccess.thecvf.com/content/ICCV2025W/FAS2025/html/Ma_UniAttackData_Unified_Physical-Digital_Attack_Detection_Challenge_ICCVW_2025_paper.html |

Chart-ready scale series (videos or images; V = videos, I = images): NUAA 2010 12,614 I; Print-Attack 2011 400 V; CASIA-FASD 2012 600 V; Replay-Attack 2012 1,200 V; MSU-MFSD 2015 280 V; OULU-NPU 2017 4,950 V; SiW 2018 4,620 V; SiW-M 2019 1,628-1,630 V; CASIA-SURF 2019 21,000 V; CelebA-Spoof 2020 625,537 I; HiFiMask 2021 54,600 V; SuHiFiMask 2023 10,195 V; WFAS 2023 1,383,300 I; UniAttackData 2024 28,706 V. Subjects: 15, 50, 50, 50, 35, 55, 165, 493, 1,000, 10,177, 75, 101, 469,920, 1,800 respectively. (NUAA total = 5,105 + 7,509 = 12,614, computed.)
