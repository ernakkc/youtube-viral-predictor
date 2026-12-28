# YouTube Viral Predictor

Predicting whether a YouTube video will go viral with machine learning.

**Team:** Eren Akkoç, Muhammed Emin Gökçek

**Short result:** With only the information we have at upload time, we can rank videos by their chance of going viral much better than random (test PR-AUC 0.731, random 0.200). But almost all of this power comes from channel size. We cannot show that our model is better than a simple rule: "the biggest 20% of the channels go viral".

## Problem

We want to predict whether a video will go viral, using only what we know **at upload time**: subscriber count, category, duration, title length, a face in the thumbnail, upload day and hour, number of tags, and description length.

## Data

Kaggle: [vedauv/what-makes-a-yt-video-go-viral-12000-vids](https://www.kaggle.com/datasets/vedauv/what-makes-a-yt-video-go-viral-12000-vids) (12,000 rows, 15 columns, 20% viral, CC0 license)

> **The data is synthetic.** The Kaggle page calls it "a synthetic YouTube-style dataset". Our results do not directly apply to the real YouTube.

> **Data leakage:** `viral` means the top 20% of the videos by views. So `views`, `likes`, `comments` and `shares` are never given to the model.

## Setup

You need Python 3.10 or newer.

```bash
git clone https://github.com/ernakkc/youtube-viral-predictor.git
cd youtube-viral-predictor
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`models/model.joblib` was saved with scikit-learn 1.7.2. If you have another version, `11-final-evaluation.ipynb` stops with a message. Run `10-model-comparison.ipynb` first, and it creates the model again.

## How to run

Open the folder in VS Code with the Jupyter extension, select the `.venv` kernel, and run the notebooks from 0 to 11, in order. In our test, these 12 notebooks ran in about 5 minutes. `10-model-comparison.ipynb` is the slowest (about 3 minutes). The data is already in the repository, so you do not need `installDataset.ipynb`.

| Notebook | What does it do? |
|---|---|
| [0-data-inspection](0-data-inspection.ipynb) | First look at the data |
| [1-missing-values](1-missing-values.ipynb) | Checks for missing values |
| [2-data-cleaning](2-data-cleaning.ipynb) | Cleans the labels, checks for duplicates and invalid values |
| [3-outliers](3-outliers.ipynb) | Shows why we keep the outliers |
| [4-train-test-split](4-train-test-split.ipynb) | Proves the data leakage, splits the data (9,600 / 2,400) |
| [5-eda](5-eda.ipynb) | Explores the data and the effect of channel size |
| [6-hypothesis-tests](6-hypothesis-tests.ipynb) | Hypothesis tests, effect sizes, confidence intervals |
| [7-feature-engineering](7-feature-engineering.ipynb) | Creates new features and the pipeline |
| [8-baseline-models](8-baseline-models.ipynb) | Simple models that we must beat |
| [9-feature-selection](9-feature-selection.ipynb) | Selects 2 of 13 candidate features |
| [10-model-comparison](10-model-comparison.ipynb) | Compares six types of models, tunes them, chooses the threshold |
| [11-final-evaluation](11-final-evaluation.ipynb) | Final evaluation on the test set |
| [regression](regression.ipynb) | Extra: predicts the number of views with linear regression (R² 0.660 on the log scale) |

## Try the model

[predict.py](predict.py) loads the saved model and predicts two example videos:

```bash
python predict.py
```

```text
Channel with 1,500,000 subscribers: {'probability': 0.553, 'viral': True}
Channel with 50,000 subscribers:    {'probability': 0.002, 'viral': False}
```

[app.py](app.py) runs a simple web page ([index.html](index.html)) and a small API for the same model. It needs two more packages:

```bash
pip install fastapi uvicorn
uvicorn app:app --reload
```

Then open http://127.0.0.1:8000, enter the information about a video and click **Predict**. The API page is at http://127.0.0.1:8000/docs.

The page asks for all the before-upload information, but the model uses only `subscriber_count` and `thumbnail_face`. Changing the other values does not change the result.

## Results (test set, 2,400 videos)

| Model | PR-AUC | F1 | ROC-AUC |
|---|---|---|---|
| Always "not viral" | 0.200 | 0.000 | 0.500 |
| Big channel rule (biggest 20%) | 0.729 | 0.653 | 0.903 |
| **Logistic regression** (subscribers + face in thumbnail, threshold 0.35) | **0.731** | **0.665** | **0.904** |

- **PR-AUC** is our main metric. It shows how well we rank the rare viral videos at the top. Accuracy is misleading, because always saying "not viral" is already 80% correct.
- The test results agree with cross-validation (PR-AUC 0.740, F1 0.659).
- The model finds 71% of the viral videos, and 63% of its "viral" answers are correct.
- The difference from the simple rule is small: +0.003 in PR-AUC and +0.013 in F1. Both 95% confidence intervals contain 0.

## Findings

1. **Channel size matters most.** The viral rate is almost 0% for the smallest 10% of the channels and 82% for the biggest 10%.
2. **Category is misleading.** 58% of the music videos are viral, but only 7% of the vlogs. When we compare channels of the same size, this difference disappears: music channels are simply bigger. The same is true for video duration.
3. **A face in the thumbnail has a small but stable relation with going viral** (22.7% against 18.2%). It stays when we compare channels of the same size.
4. **We found no clear relation** for upload day, upload hour and title length. The number of tags has a very small real effect (about 7% more views for 10 more tags), but it does not improve the model.
5. **Complex models did not help.** After tuning, random forest, gradient boosting and KNN did not beat a logistic regression with two features.
6. **Leakage makes the results look too good.** With the columns known after upload, PR-AUC is 1.00. Without them, the same model gets 0.71.

## Limitations

1. **The data is synthetic.** It has no missing values and no duplicates, and the highest subscriber count is exactly 100,000,000. Our findings describe this dataset, not the real YouTube.
2. **"Viral" means total views here.** Big channels have an advantage from the start. A definition adjusted for channel size would be fairer.
3. **The model does not help small channels.** In the test set, it never says "viral" for the smallest 60% of the channels.
4. **Important information is missing:** the title text, the thumbnail image, the history of the channel and the upload date.
5. **There is no channel ID.** Videos of the same channel can be in both the training and the test set.
6. **Our findings show relations, not causes.** We cannot say that adding a face to a thumbnail makes a video go viral.

## License

[MIT](LICENSE)
