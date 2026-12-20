# discom-ai ⚡

Electricity companies in India (DISCOMs) have two big headaches: guessing how much power people will need next week, and working out who is stealing it. I'm building a project that tries to help with both.

I'm adding to it a day at a time, so it's still half-built 🚧 The data part, the forecast and the thief-catching work. Next up is asking questions about tariff PDFs.

![One meter's usage dropping by 79% after theft starts](docs/images/stolen_meter.png)

That's one of my fake thieves 🕵️ Usage falls off a cliff in March 2013 and never really recovers. The theft model's job is to spot meters like this one.

## Where it's at

- [x] Config, Docker and the boring setup stuff
- [x] Clean 1,000 households of smart meter data with Spark
- [x] Add feeders and some electricity thieves
- [x] A very simple forecast to beat
- [x] LightGBM forecast
- [x] Theft detection
- [ ] Ask questions about tariff PDFs, in Hindi or English 👈 next
- [ ] An agent that ties it all together
- [ ] API, small UI, deployment

**Forecast error so far (WAPE, lower is better):**

| | Error |
|---|---|
| "Next Friday at 7pm will look like last Friday at 7pm" | 12.96% |
| LightGBM | 10.34% |
| LightGBM, without knowing next week's weather | 10.62% |

That last row is the honest one, since I can't actually know next week's temperature 🌦️ It also tends to guess evening peaks too low, which I still need to fix.

**Catching thieves (875 homes, 28 of them stealing, and only 9 visits allowed):**

| | Thieves in its top 9 |
|---|---|
| Isolation Forest, which just looks for odd homes | 0 |
| XGBoost, which learned from examples | 9 |

Turns out odd and dishonest are very different things 😅 Before you get too impressed by the 9: it's one week, and I made the thieves myself. All 9 are the type that goes silent at night. The ones who just use less are harder, and only 8 of those 15 make it into the top 30.

## About the data

I couldn't find good public smart meter data for India, so I used the [London smart meter dataset](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) from Kaggle. The readings are real, but two things are made up:

- **The feeders.** The dataset doesn't say which meter hangs off which feeder, so I split the homes into 5 zones and 20 feeders.
- **The thieves.** Nobody labels theft in public data, so I picked 30 meters and tampered with their readings. Half lose 40-80% of their usage, and the other half go almost silent at night 🌙

So any theft score in this repo tells you how well I catch *my* thieves, not real ones.

## Things that tripped me up 🐛

- **The holiday file had days and months swapped**, but only when the day was 12 or less. Nothing crashes, you just quietly get the wrong holidays.
- **Demand looked like it was growing like crazy in 2012.** It wasn't. They were still installing meters. I only use data from October 2012 onwards now.
- **It's really easy to cheat by accident.** If you're forecasting a week ahead, you can't use yesterday's load, because you won't have it yet. There's a test that scrambles the last week of data and checks that none of the model's inputs change.

- **Old thieves start to look normal.** I compare each home with its own past. But if someone has been stealing for months, the stealing *becomes* their past. Right after it starts, usage looks about 68% lower. Half a year later, only 40%. Not fixed yet.

## Running it

You'll need Python 3.11, [uv](https://docs.astral.sh/uv/), Java 17 or newer (Spark needs it) and Docker.

```bash
git clone https://github.com/dishaavermaa/discom_AI.git
cd discom_AI
cp .env.example .env    # then change the password
make install
make up                 # starts Postgres and MLflow
```

Download the Kaggle data and arrange it like this:

```
data/raw/smart_meters/
├── halfhourly/                    <- only block_0.csv to block_19.csv (1,000 homes)
├── informations_households.csv
├── weather_hourly_darksky.csv
└── uk_bank_holidays.csv
```

Then:

```bash
make data     # about 5 minutes, go get some coffee ☕
make train    # train both models, forecast 7 days, list the homes to inspect
make check    # linting and tests
```

## Finding your way around

- `src/discom_ai/data` takes the raw CSVs and turns them into clean tables
- `src/discom_ai/features` makes the inputs for the model
- `src/discom_ai/models` has the forecasts and the theft detection
- `configs/settings.yaml` has all the numbers you might want to change

Spotted something wrong? Open an issue, I'd love to know 💛
