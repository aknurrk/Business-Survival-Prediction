# Restaurant activity on Yelp

I used Yelp reviews and check-ins to estimate how long restaurants stayed active. I measured the time between the first and last recorded activity. A restaurant could still be open after its last review.

I grouped restaurants in the top quarter by recorded lifetime and tested how well three models identified them. Gradient boosting did best, with a test ROC-AUC of **0.836**.

![Test ROC-AUC was 0.781 for logistic regression, 0.805 for random forest and 0.836 for gradient boosting](figure.svg)

[Slides](Aknur_presentation.pdf) · [Full analysis](Final%20project%20analysis.pdf)

## Why compare three models?

I used logistic regression as an interpretable baseline and tree models to capture nonlinear patterns in early check-ins, local competition and pricing. The test ROC-AUC rose from 0.781 for logistic regression to 0.805 for random forest and 0.836 for gradient boosting. These scores describe the ranking of recorded activity spans.

## What I found

Restaurants with very few check-ins in the first six months tended to have shorter activity histories. The difference was smaller among restaurants that already had a lot of check-ins.

I also looked at whether Yelp listed each restaurant as closed. The link between competition and closure varied by price range. Adding curves to the logistic model barely changed its test ROC-AUC, from about 0.69 to 0.70. Some inputs cover the full review history, so this analysis can't predict a new restaurant's chances on opening day.

<details>
<summary>More charts from the analysis</summary>

### Recorded lifetime

<img width="615" height="372" alt="image" src="https://github.com/user-attachments/assets/c912c9b2-7d94-426d-9838-11a19d6f52e9" />

### Check-ins, competition and chains

<img width="643" height="376" alt="image" src="https://github.com/user-attachments/assets/e226ec8c-70ca-4b05-ae17-1894d49e9b56" />

<img width="626" height="375" alt="image" src="https://github.com/user-attachments/assets/46e51de5-0071-4f8b-ad2e-532ddd47791a" />

<img width="476" height="298" alt="image" src="https://github.com/user-attachments/assets/930a1f64-e288-4614-95bf-ed90786bd478" />

### Principal components

<img width="505" height="418" alt="image" src="https://github.com/user-attachments/assets/f0b4a7a9-39be-415e-bf50-4a1d4db08249" />

<img width="507" height="352" alt="image" src="https://github.com/user-attachments/assets/2aa08ca1-f882-4f89-b083-72f91f41d86e" />

### Restaurant groups

<img width="534" height="375" alt="image" src="https://github.com/user-attachments/assets/d615f7bf-57ad-4224-8356-45134c81261d" />

<img width="530" height="322" alt="image" src="https://github.com/user-attachments/assets/a8de7b34-c5ba-4ca0-8449-d46064af52ae" />

### Model comparison

<img width="665" height="372" alt="image" src="https://github.com/user-attachments/assets/19fc65ca-3d45-4a69-a4c9-bddcd640bebd" />

### Feature importance

<img width="692" height="400" alt="image" src="https://github.com/user-attachments/assets/c9484d18-1810-4d3a-a5b1-9764972035e0" />

### How predictions change

<img width="698" height="418" alt="image" src="https://github.com/user-attachments/assets/b3964372-1ba6-48d7-a969-da0239d27101" />

<img width="717" height="418" alt="image" src="https://github.com/user-attachments/assets/8229096c-617b-4494-b188-ad2bf533f2fa" />

### Closure and competition

<img width="689" height="474" alt="image" src="https://github.com/user-attachments/assets/1cd20353-3f8b-47c3-b034-64d2fc7ec1e7" />

<img width="701" height="428" alt="image" src="https://github.com/user-attachments/assets/7b338e4a-fe38-4aaa-a98f-5012ef0586e1" />
</details>

## Python example

[closure.py](closure.py) uses ratings and review counts to classify closure status in cities left out of training. I tested the script on sample records only. The figures above come from the original study.

I held out entire cities so the classifier had to generalize to places it had never seen. A logistic regression using star ratings and log review counts gives a simple baseline for that test.

Use Python 3.12 in a fresh environment. Obtain the business JSON Lines file from the [Yelp Open Dataset](https://business.yelp.com/data/resources/open-dataset/). Keep that file outside the Git repository.

```sh
git clone https://github.com/aknurrk/Business-Survival-Prediction.git
cd Business-Survival-Prediction
python -m pip install -r requirements.txt
python closure.py /path/to/yelp_academic_dataset_business.json
```

Replace the path with your local file. The script prints the number of held-out restaurants and the snapshot ROC-AUC. The original lifetime analysis is documented in the report and slides.
