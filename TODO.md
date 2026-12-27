# To do

## Text columns in imputation

`simple_model()` treats text as categories, and `add()` accepts text predictors without `C()` for LightGBM,
Regression, RandomForest, Multinomial and OrderedCategorical. What's left:

- [ ] `add()` for a text variable with the default model (LightGBM) crashes partway through the run, with an error
      that doesn't name the column (`could not convert string to float: 'div'`). Stop before the run starts, and
      say to use `Multinomial` or `OrderedCategorical`
