# Example experiments

These `.conf` files are inputs for the `umembench` binary. They are deliberately
small and explicit: every value that influences a measurement is written down
here rather than defaulted silently.

Run one with:

```sh
./build/umembench --config experiments/cpu_baseline.conf
```

Sweep a parameter without editing the file (later `--set` wins over the file):

```sh
for size in 32KiB 256KiB 1MiB 4MiB 16MiB 64MiB 256MiB; do
  ./build/umembench --config experiments/cpu_latency_chase.conf \
      --set working_set=$size --set experiment_id="chase-$size"
done
```

Notes that save you from a bad experiment:

* `working_set` must be an exact multiple of `stride`.
* `repetitions` must be >= 2, otherwise there is no standard deviation.
* `latency_chase` always forces `pattern = random` (it is a pointer chase).
* `backend = auto` resolves to `cpu`. Pass `backend = vulkan` explicitly to
  measure the integrated GPU, and check `--list-backends` first.
