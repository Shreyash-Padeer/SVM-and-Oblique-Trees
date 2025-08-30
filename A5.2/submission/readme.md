Created By:
Somesh Agrawal(2024AIB2292)
Shreyash Padeer(2024AIB2800)

Made changes to the Logistic Model. Used a SkLearn Model with lbfgs with max iterations 10000.
Used the max deoth of 7 whilet training the decision tree, Pruning is run based on validation data.
New pruned class is assigned label of the existing train class after pruning rather than the validation.
run the code using the following commands.

python3 comp_decision_tree.py test train.csv val.csv test.csv prediction.csv weight.csv