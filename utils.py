def list_columns_to_dropna(df, column_list):
    for column in column_list:
        df = df[df[column].notna()]
    return df
