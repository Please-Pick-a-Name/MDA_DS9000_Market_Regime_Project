SEED = 30009000
START, END = "2005-02-18", "2026-11-27"   # START: first Friday with a full 60-day GLD correlation (GLD began trading 18 Nov 2004); END: last full week before the freeze
TRAIN_END, VAL_END = "2017-12-31", "2021-12-31"   # test = 2022 onward
REGIME_NAMES = {0: "calm", 1: "falling", 2: "panicked"}   # B may rename label 1 to "turbulent" (see naming rule in Person B)

def split(df):
    return df.loc[:TRAIN_END], df.loc["2018":VAL_END], df.loc["2022":]
