# V1b: diagnostic added after seeing V1 (2026-12-22, not pre-registered)

V1 gave AUC 0.980 and EER 4.6 %, far from the 99.65 % LFW accuracy listed for these weights. About 4.6 % of genuine pairs score like impostor pairs. Suspected cause: `infer.crop_with_face_box` takes the largest detected face, and an LFW photo can contain a larger bystander, while the labelled person is at the centre.

Test, written before running: same pairs, same code, one change: the detector passes on only the face whose centre is nearest to the image centre. If the cause is right, most genuine pairs below 0.3 in V1 move up and the pairs whose chosen face did not change keep their score. V1 stays the registered result; V1b is reported beside it as a diagnostic.
