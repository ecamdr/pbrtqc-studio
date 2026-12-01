from dataclasses import dataclass, asdict, field
from time import strftime
from typing import Callable, List, Tuple
import pandas as pd
import numpy as np
import os
import joblib

    
@dataclass
class CommonDfColsNames:
    sampling_time : str
    gender : str
    age : str
    admission : str
    result : str

    def to_dict(self):
        return asdict(self)


@dataclass
class CommonConfigs:
    selected_analyte: str
    output_path: str
    icu_filter: List[str]
    inpatient_filter: List[str]
    emergency_filter: List[str]
    outpatient_filter: List[str]
    ppd : int
    column_for_sorting : str
    target_population : str
    tea : float
    lower_measurement_limit : float
    upper_measurement_limit : float
    allocation_ratio : float = 0.6
    age_filter : Tuple = (18, )
    def to_dict(self):
        return asdict(self)

@dataclass
class DataLoader:


    def __init__(self, lang_specific_cols : CommonDfColsNames, 
                 common_cols : CommonDfColsNames, 
                 common_config: CommonConfigs, male_naming : str, female_naming: str
                 ):

        self.lang_specific_cols = lang_specific_cols
        self.common_cols = common_cols
        self.common_config = common_config
        if not os.path.exists(self.common_config.output_path):
            os.makedirs(self.common_config.output_path)
        self.df_org_whole = pd.DataFrame()
        self.df_org_training = pd.DataFrame()
        self.df_org_test = pd.DataFrame()
        self.male_naming = male_naming
        self.female_naming = female_naming

    
   
    # --------------------------------- Helpers --------------------------------- #
    
    def Contains_any(self, text: str, patterns: list[str]) -> bool:
        return any(p.lower() in text.lower() for p in patterns if isinstance(text, str))
    


    # --------------------------------- Helpers --------------------------------- #
    
    def Read_DataFrame(self, prepared_df_before: bool, df_path: str, save: bool):
        folder_path = os.path.dirname(df_path)

        # Read the data
        if df_path.endswith(".xlsx"):
            self.df_org_whole = pd.read_excel(df_path)
        elif df_path.endswith(".csv"):
            self.df_org_whole = pd.read_csv(df_path, low_memory=False)
        else:
            raise ValueError("Unsupported Data File Format or No Data File")

        

        if prepared_df_before is not True:
            # Column checks and cleaning
            if self.lang_specific_cols:
                allowed_cols = set(self.lang_specific_cols.to_dict().values())
                extra_cols = [c for c in self.df_org_whole.columns if c not in allowed_cols]
                if extra_cols:
                    self.df_org_whole.drop(columns=extra_cols, inplace=True, errors="ignore")

            # Type conversions
            if self.lang_specific_cols:
                for col in [self.lang_specific_cols.age, self.lang_specific_cols.result]:
                    if col in self.df_org_whole.columns:
                        self.df_org_whole[col] = pd.to_numeric(self.df_org_whole[col], errors="coerce")
                for col in [self.lang_specific_cols.gender, self.lang_specific_cols.admission]:
                    if col in self.df_org_whole.columns:
                        self.df_org_whole[col] = self.df_org_whole[col].astype(str).str.strip()
                if self.lang_specific_cols.sampling_time:
                    self.df_org_whole[self.lang_specific_cols.sampling_time] = pd.to_datetime(
                        self.df_org_whole[self.lang_specific_cols.sampling_time], errors="coerce"
                    )

            # Age filter
            if len(self.common_config.age_filter) == 1:
                lower = self.common_config.age_filter[0]
                mask = self.df_org_whole[self.lang_specific_cols.age] >= lower
            elif len(self.common_config.age_filter) == 2:
                lower, upper = self.common_config.age_filter
                mask = (self.df_org_whole[self.lang_specific_cols.age] >= lower) & \
                       (self.df_org_whole[self.lang_specific_cols.age] <= upper)
            else:
                raise ValueError("age_filter tuple must have 1 or 2 elements")

            self.df_org_whole = self.df_org_whole[mask].dropna().reset_index(drop=True)

            # Population strategies
            pop_strategies: dict[str, Callable[[str], bool]] = {
                "All": lambda x: True,
                "Inpatient": lambda x: self.Contains_any(x, self.common_config.inpatient_filter)
                                       and not self.Contains_any(x, self.common_config.emergency_filter)
                                       and not self.Contains_any(x, self.common_config.outpatient_filter)
                                       and not self.Contains_any(x, self.common_config.icu_filter),
                "ICU": lambda x: self.Contains_any(x, self.common_config.icu_filter)
                                  and not self.Contains_any(x, self.common_config.emergency_filter)
                                  and not self.Contains_any(x, self.common_config.outpatient_filter)
                                  and not self.Contains_any(x, self.common_config.inpatient_filter),
                "Emergency": lambda x: self.Contains_any(x, self.common_config.emergency_filter)
                                       and not self.Contains_any(x, self.common_config.inpatient_filter)
                                       and not self.Contains_any(x, self.common_config.outpatient_filter)
                                       and not self.Contains_any(x, self.common_config.icu_filter),
                "Outpatient": lambda x: not self.Contains_any(x, self.common_config.emergency_filter)
                                             and not self.Contains_any(x, self.common_config.inpatient_filter)
                                             and not self.Contains_any(x, self.common_config.icu_filter),
            }

            # Hedef pop validasyonu
            if self.common_config.target_population not in pop_strategies:
                raise ValueError("Invalid target_pop")

            # Add a 0/1 column for each population
            for name, fn in pop_strategies.items():
                col = f"popflag_{name.replace(' ', '_').lower()}"
                self.df_org_whole[col] = (
                    self.df_org_whole[self.lang_specific_cols.admission].apply(fn).astype(int)
                )

            # Cinsiyet normalize etme
            self.df_org_whole[self.lang_specific_cols.gender] = self.df_org_whole[
                self.lang_specific_cols.gender
            ].replace({self.male_naming: "MALE", self.female_naming: "FEMALE"})

            # Rename the columns according to common_cols
            old_cols = self.lang_specific_cols.to_dict()
            new_cols = self.common_cols.to_dict()
            self.df_org_whole = self.df_org_whole[list(old_cols.values()) + 
                                                  [c for c in self.df_org_whole.columns if c.startswith("popflag_")]]
            self.df_org_whole = self.df_org_whole.rename(columns={old_cols[k]: new_cols[k] for k in old_cols})
            self.df_org_whole = self.df_org_whole[
            (self.df_org_whole[self.common_cols.result] > self.common_config.lower_measurement_limit) &
            (self.df_org_whole[self.common_cols.result] < self.common_config.upper_measurement_limit)
            ]
            self.df_org_whole = self.df_org_whole.sort_values(by=self.common_config.column_for_sorting).reset_index(drop=True)

            
            # Saving
            if save:
                # Select the core columns
                save_cols = [
                    self.common_cols.sampling_time,
                    self.common_cols.gender,
                    self.common_cols.age,
                    self.common_cols.admission,
                    self.common_cols.result,
                ]
                # Add the admission flag columns
                admission_flag_cols = [c for c in self.df_org_whole.columns if c.startswith("popflag_")]
                save_cols.extend(admission_flag_cols)

                out_df = self.df_org_whole[save_cols]
                out_df.to_csv(f"{folder_path}/{self.common_config.selected_analyte}_prepared.csv", index=False)
             
        
        def _enforce_strict_ppd(df, ppd, min_last_day=1000):
            """
            Trims df to a whole multiple of ppd.
            The last (partial) day is dropped if it is shorter than min_last_day.
            The day_index column is rebuilt.
            """
            n = len(df)
            rem = n % ppd
            if rem and rem < min_last_day:
                df = df.iloc[: n - rem].copy()
            else:
                df = df.copy()  # take a copy even if nothing changes
            df.reset_index(drop=True, inplace=True)
            df["day_index"] = df.index // ppd
            
            return df
        
        def _add_daily_mean(df, result_col):
            """
            Computes the daily mean by day_index.
            """
            df = df.copy()
            df["daily_mean"] = df.groupby("day_index")[result_col].transform("mean")
            return df

        self.df_org_whole = self.df_org_whole.drop_duplicates().reset_index(drop=True)
        split_point = int(len(self.df_org_whole) * self.common_config.allocation_ratio)
        print(self.df_org_whole[self.common_cols.result].min(), self.df_org_whole[self.common_cols.result].max())
        # Whole
        self.df_org_whole["day_index"] = self.df_org_whole.index // self.common_config.ppd
        self.df_org_whole = _enforce_strict_ppd(self.df_org_whole, self.common_config.ppd, 1000)
        self.df_org_whole = _add_daily_mean(self.df_org_whole, self.common_cols.result)
        self.df_org_whole.name = "Whole"
        
        # Training
        self.df_org_training = self.df_org_whole.iloc[:split_point].copy()
        self.df_org_training = _enforce_strict_ppd(self.df_org_training, self.common_config.ppd, 1000)
        self.df_org_training = _add_daily_mean(self.df_org_training, self.common_cols.result)
        self.df_org_training.name = "Training"
        
        # Test
        self.df_org_test = self.df_org_whole.iloc[split_point:].copy()
        self.df_org_test = _enforce_strict_ppd(self.df_org_test, self.common_config.ppd, 1000)
        self.df_org_test = _add_daily_mean(self.df_org_test, self.common_cols.result)
        self.df_org_test.name = "Test"
        
        
        
        print(self.df_org_whole.columns)
        print(self.df_org_whole)
        print(self.df_org_test)
        print(self.df_org_training)
        print(self.df_org_whole["Results"].max(), "-", self.df_org_whole["Results"].min())