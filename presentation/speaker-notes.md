# Eight-minute presentation

The ten slides take 5 minutes 25 seconds. The live demonstration lasts 85 seconds, leaving 70 seconds for questions. Brackets mark presenter cues. Before speaking, open the [NYC market replay for November 30, 2026](../dashboard/demo.html?marketDate=2026-11-30#marketExplorer) in a fresh desktop tab. Keep the default Three-model blend and Day selected. Leave the [2018 household study](../dashboard/demo.html#pricing) ready in a second tab. Both work offline.

## 1 · Goal and novelty · 0:00–0:30

A New York City electricity supplier can act on a forecast twice. In the morning it buys power for tomorrow. In the afternoon it can offer households a lower price to run appliances later. We trained demand models on 2012 data and tested them in 2018. Almost all the savings came from changing the morning purchase.

## 2 · Data and acquisition · 0:30–1:05

We followed two groups of 250 simulated homes across both weather years. They had no homes in common, but both faced the same 2018 weather and wholesale prices. A separate ResStock release supplied the hundred homes in our pricing study. We matched electricity use to hourly prices and archived forecasts. We kept both one o’clock hours in November. Meter readings from 390 Manhattan apartments let us test forecasts on actual demand.

## 3 · Methods and decision times · 1:05–1:40

At four in the morning, we order tomorrow’s power. We allow six hours for a weather forecast to arrive and exclude later forecasts. By four in the afternoon, we know the day-ahead price and set household rates. We can add weather to either forecast, to both or to neither. On delivery day we buy any shortfall at the real-time price. A surplus earns that same price.

## 4 · Methods and forecast controls · 1:40–2:15

We fit each group’s ridge models on its own 2012 data. The first week of 2018 supplied recent demand. From January eighth on, we updated that history daily and kept the models fixed. Adding weather forecasts cut hourly error by over forty percent in each group. For Manhattan, we trained on 2019 and 2020, selected models in 2021 and tested in 2022. Forecasts helped even with recent temperatures in both models.

## 5 · Technology and recovery · 2:15–2:50

Arrow aligns the readings. Spark checks the hourly totals. Python predicts demand, tests prices and calculates bills. The dashboard opens those results offline. We also replayed the decisions as events. A revised meter reading can change a bill, so we kept each version. We interrupted a database write halfway through a batch, then restarted from the last commit. Across the replay cases, every hourly cost and all thirty-six hundred bills matched the batch calculation.

## 6 · Technology and scale · 2:50–3:25

To test storage, we repeated the same profiles until the year contained over two billion rows. Adding the month filter let Spark skip unrelated files and almost halved the July query time. For the second test we used the original profiles. We tried 105 prices on each of 184 days, or about 248 million household schedules. The graphics processor took under six seconds, and almost four of those seconds went into setup.

## 7 · Results from the morning order · 3:25–4:00

For the first 250 homes, weather saved the supplier about 497 dollars on its share of a larger order. Changes in appliance use cost four cents under one reference rate and saved eight under the other. The chart shows the separate six-month study of a hundred homes. Again, nearly all the savings came from the order. Buying alone in whole megawatts erased the purchase savings in both studies.

[Both groups of 250 had smaller forecast errors every month, yet February purchases cost more. Only the first group entered the 358-day pricing simulation. Its 2012 and 2017 reference rates came from prices in those years. Both 28-day block intervals include zero. The 100-home study spans 4,417 hours. Its purchase saving was inconclusive after adjustment for multiple comparisons. With its weather order fixed, changing only the afternoon forecast raised wholesale costs by $0.00144.]

## 8 · Results from hourly pricing · 4:00–4:40

For the hundred homes, we now hold the weather order fixed. Sixty-four can delay laundry or dishwashing by up to three hours. We compare rates with the same expected receipts. Choosing the cheapest schedule raised the daily peak above flat pricing on 35 days. Adding a penalty for peaks cut that count to ten. A simple evening premium came close on average. Neither of those last two rules changed the highest demand we saw all six months.

## 9 · Thermostat stress test · 4:40–5:05

We then tested hourly and flat rates with the same thermostat controller for 12,854 homes. With heat pumps in every home, the average daily peak fell by about 307 kilowatts. But at the hour when New York State needed the most electricity, the homes used more. Equipment size mattered for comfort too.

[If asked about coverage, a separate test used published equipment ratings and the homes eligible for an upgrade. Applying the cooling tariff to those heat pumps increased average relief, yet the six-month maximum rose from 28.19 MW at flat rates to 29.44 MW.]

## 10 · Protected bills and live demo · 5:05–5:25 · Live Demo 5:25–6:50

For the hundred homes, we cap each monthly energy bill at two percent above flat. Even if every household could move all laundry and dishwashing to the cheapest hour each day, the supplier would still fall at least 674 dollars short.

**Live Demo Step 1 (5:25–5:50)**

[Switch to NYC market. Confirm November 30, 2026 and Three-model blend. Select Year to date. Point to the July decline and the November endpoint.]

This is a separate, citywide market replay. Demand stays fixed. We changed how the supplier ordered energy, using the grid operator’s early forecast as the benchmark. The new order lost ground in July but saved about 935 thousand dollars through November at historical prices. Those are wholesale savings.

**Live Demo Step 2 (5:50–6:10)**

[Choose Order & tariff. Stay at 100 homes. Click the purchase chart and press End. Under How the supplier buys, choose Standalone order.]

Here are the hundred simulated homes from July through December 2018. The line ends at 125 dollars and 35 cents. Change only how the supplier buys. With a whole-megawatt order the line goes flat.

**Live Demo Step 3 (6:10–6:25)**

[Restore Fractional allocation in a larger book. Select Bills & peaks. Under Posted price, switch from Peak-aware to Cost only.]

Here we keep the order fixed. Watch the number of days above the flat peak. Removing the peak penalty takes it from ten to 35.

**Live Demo Step 4 (6:25–6:50)**

[Restore Peak-aware. Change Monthly allowance over flat from 2% to 0%. Point out the bill count and the supplier account.]

Now no household pays above its flat bill. The schedules stay fixed, so peak demand stays the same. The supplier returns more money and its deficit grows. At the original reference rate, even the largest allowed payments fall short of the cost of energy.

[Leave the comparison open for questions until 8:00. The supplier’s deficit rose from $1,176.78 to $1,280.56. The average daily peak reduction remained 0.334 kW.]

[Offline fallback if the browser is unavailable. Use the market capture on slide 10, the purchase chart on slide 7 and the tariff comparison on slide 8. Slide 10’s bill calculation assumes perfect foresight. The simulated tariff itself lost $1,176.78.]

[For questions on break-even pricing, return to 2% and choose Break even · raise both. The reference rises to 4.0297 cents per kWh. All 600 bills exceed the old ceiling. The new price uses six months of costs known only after delivery.]
