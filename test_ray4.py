import ray

@ray.remote
def test_call_none():
    f = None
    return f("test")

ray.init(ignore_reinit_error=True)
print(ray.get(test_call_none.remote()))
