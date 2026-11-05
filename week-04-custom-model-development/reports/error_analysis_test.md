# Error analysis (test, 1936 images)

Positive class: **busy**. Overall accuracy **97.26%**.

## Confusion matrix

| | predicted busy | predicted free |
|---|---|---|
| **true busy** | TP = 1197 | FN = 34 |
| **true free** | FP = 19 | TN = 686 |

## Precision / recall

| class | precision | recall | F1 |
|---|---|---|---|
| busy | 0.9844 | 0.9724 | 0.9783 |
| free | 0.9528 | 0.9730 | 0.9628 |
| macro avg | 0.9686 | 0.9727 | 0.9706 |

False positive rate (free predicted busy): **2.70%** | False negative rate (busy predicted free): **2.76%**

## Per camera

| camera   |   n |   accuracy |   precision |   recall |     f1 |   FP |   FN |
|:---------|----:|-----------:|------------:|---------:|-------:|-----:|-----:|
| A        | 968 |     0.9959 |      0.9983 |   0.9949 | 0.9966 |    1 |    3 |
| B        | 968 |     0.9494 |      0.9716 |   0.9521 | 0.9617 |   18 |   31 |

## Where the errors are (grouped by spot)

| spot   | true   | pred   |   errors |   first |   last |   share_% |
|:-------|:-------|:-------|---------:|--------:|-------:|----------:|
| B5     | busy   | free   |       31 |    0925 |   1540 |      58.5 |
| B33    | free   | busy   |        7 |    0950 |   1020 |      13.2 |
| B21    | free   | busy   |        5 |    1605 |   1630 |       9.4 |
| A1     | busy   | free   |        3 |    0845 |   0925 |       5.7 |
| B43    | free   | busy   |        2 |    1605 |   1620 |       3.8 |
| B11    | free   | busy   |        2 |    0930 |   0940 |       3.8 |
| B5     | free   | busy   |        2 |    1745 |   1805 |       3.8 |
| A13    | free   | busy   |        1 |    1620 |   1620 |       1.9 |

## Most confident errors (likely label noise / occlusion; inspect these images)

| name                   | true   | pred   |   conf |
|:-----------------------|:-------|:-------|-------:|
| B_20150708_1000_33.jpg | free   | busy   | 0.9999 |
| B_20150708_0950_33.jpg | free   | busy   | 0.9988 |
| B_20150708_1010_33.jpg | free   | busy   | 0.9986 |
| B_20150708_0955_33.jpg | free   | busy   | 0.9985 |
| B_20150708_1015_33.jpg | free   | busy   | 0.9932 |
| B_20150708_1005_33.jpg | free   | busy   | 0.9931 |
| B_20150708_1020_33.jpg | free   | busy   | 0.9841 |
| B_20150708_1605_43.jpg | free   | busy   | 0.9809 |
