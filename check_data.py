import csv
import statistics
import collections

rows = list(csv.reader(open("landmarks.csv")))
data = rows[1:]

counts = collections.Counter(r[0] for r in data)
print("Total samples:", len(data))
print("Per label:", dict(counts))

bad = [r for r in data if len(r) != 43]
print("Rows with wrong length (should be 0):", len(bad))

vals = [float(v) for r in data for v in r[1:]]
outside = sum(1 for v in vals if not 0 <= v <= 1)
print("Values outside 0 to 1 (should be 0):", outside)

for lab in sorted(counts):
    xs = [float(r[1]) for r in data if r[0] == lab]   # wrist x
    ys = [float(r[2]) for r in data if r[0] == lab]   # wrist y
    print(f"{lab}: wrist x mean {statistics.mean(xs):.3f}, sd {statistics.stdev(xs):.3f} | "
          f"y mean {statistics.mean(ys):.3f}, sd {statistics.stdev(ys):.3f}")