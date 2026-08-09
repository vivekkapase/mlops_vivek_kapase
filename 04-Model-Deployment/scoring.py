#!/usr/bin/env python
# coding: utf-8

# # Homework04

# In[1]:


import pickle
import pandas as pd
import warnings
import os

warnings.filterwarnings("ignore")


# In[2]:


with open("model.bin", "rb") as f_in:
    dv, model = pickle.load(f_in)


# In[3]:


from pathlib import Path
from urllib.request import urlretrieve

categorical = ["PULocationID", "DOLocationID"]
columns_to_load = [
    "PULocationID",
    "DOLocationID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
]
data_url = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-03.parquet"
data_path = Path("data/yellow_tripdata_2023-03.parquet")


def get_local_data(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        urlretrieve(url, destination)
    return destination


def read_data(filename):
    df = pd.read_parquet(filename, columns=columns_to_load)

    df["duration"] = df.tpep_dropoff_datetime - df.tpep_pickup_datetime
    df["duration"] = df.duration.dt.total_seconds() / 60

    df = df[(df.duration >= 1) & (df.duration <= 60)].copy()

    df[categorical] = df[categorical].fillna(-1).astype("int").astype("str")

    return df


local_file = get_local_data(data_url, data_path)
df = read_data(local_file)

dicts = df[categorical].to_dict(orient="records")
X_val = dv.transform(dicts)
y_pred = model.predict(X_val)


# ## Q1. Notebook What's the standard deviation of the predicted duration for this dataset?

# In[4]:


print("The stardard deviation of the predictions is: ", round(y_pred.std(), 3))


# ## Q2 Preparing the output

# In[5]:


df["ride_id"] = (
    df["tpep_pickup_datetime"].dt.year.astype(str).str.zfill(4)
    + "/"
    + df["tpep_pickup_datetime"].dt.month.astype(str).str.zfill(2)
    + "_"
    + df.index.astype(str)
)

df_result = df[["ride_id"]].copy()
df_result["duration"] = y_pred

os.makedirs("output", exist_ok=True)
output_file = "output/result.parquet"
df_result.to_parquet(output_file, engine="pyarrow", compression=None, index=False)


# In[6]:


size_bytes = os.path.getsize(output_file)
size_mb = size_bytes / (1024 * 1024)

print(f"The output file size: {size_bytes:,} bytes ({size_mb:.2f} MB)")


# ## Q3 Creating the scoring script

# In[ ]:


import importlib.util
import subprocess
import sys

if importlib.util.find_spec("nbconvert") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "nbconvert"])

subprocess.check_call(
    [
        sys.executable,
        "-m",
        "nbconvert",
        "--to",
        "script",
        "homework04.ipynb",
        "--output",
        "scoring",
    ]
)


# In[8]:


from pathlib import Path

print(Path.cwd())


# ## Q4. Virtual environment

# In[9]:


from pathlib import Path

workspace_root = Path.cwd().parent
lockfiles = list(workspace_root.rglob("uv.lock"))

if lockfiles:
    lockfile = lockfiles[0]
    lines = lockfile.read_text(encoding="utf-8").splitlines()

    for i, line in enumerate(lines):
        if "scikit-learn" in line:
            for nearby_line in lines[i:i + 10]:
                if "hash" in nearby_line:
                    print(nearby_line.strip())
                    break
            else:
                print(f"Found scikit-learn in {lockfile}, but no nearby hash entry was found.")
            break
    else:
        print(f"scikit-learn was not found in {lockfile}.")
else:
    print("No uv.lock file was found in the workspace.")


# ## Q5 Parametrize the script

# In[10]:


get_ipython().system('python src/scoring.py 2023 04')


# ## Q6 Docker container

# In[11]:


# Dockerfile with uv
with open("Dockerfile", "r") as f:
    dockerfile_content = f.read()
print("\nDockerfile content:\n")
print(dockerfile_content)


# In[14]:


get_ipython().system('docker build -t taxi-duration-prediction .')


# In[15]:


# Run the container
get_ipython().system('docker run --rm taxi-duration-prediction')

