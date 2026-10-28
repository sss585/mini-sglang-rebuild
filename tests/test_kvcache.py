"""M2: kvcache/mha_pool.py 的 MHAKVCache。

池形状：
    [num_pages, page_size, num_kv_heads, head_dim]

线性位置：
    out_loc = page_id * page_size + 页内偏移

运行（此时应报 ModuleNotFoundError，这就是 RED）：
    scripts/run_rebuild.sh tests/test_kvcache.py
"""

from __future__ import annotations

import torch

from minisgl.kvcache.mha_pool import MHAKVCache


def make_pool(dtype: torch.dtype = torch.float32) -> MHAKVCache:
    return MHAKVCache(
        num_kv_heads=2,
        num_layers=3,
        head_dim=4,
        num_pages=2,
        page_size=4,
        dtype=dtype,
        device=torch.device("cpu"),
    )


def test_shape_and_properties() -> None:
    pool = make_pool()

    assert pool.num_layers == 3
    assert pool.dtype == torch.float32
    assert pool.device == torch.device("cpu")

    # 每层一个 [num_pages, page_size, num_kv_heads, head_dim]
    assert pool.k_cache(0).shape == (2, 4, 2, 4)
    assert pool.v_cache(2).shape == (2, 4, 2, 4)

    # 底层是一整块 [2, layers, pages, page_size, heads, dim]
    assert pool._kv_buffer.shape == (2, 3, 2, 4, 2, 4)


def test_store_kv_across_page_boundary() -> None:
    """out_loc 可以跨页；写完后按线性位置能精确读回。"""
    pool = make_pool()

    # 先把整层填成 -1，方便检查"没写的位置"是否保持不动
    pool.k_cache(1).fill_(-1)
    pool.v_cache(1).fill_(-1)

    # page_size=4，位置 0/3 在 page 0，位置 4/7 在 page 1
    out_loc = torch.tensor([0, 3, 4, 7], dtype=torch.int32)
    k = torch.arange(4 * 2 * 4, dtype=torch.float32).reshape(4, 2, 4)
    v = k + 1000

    pool.store_kv(k, v, out_loc, layer_id=1)

    k_flat = pool.k_cache(1).view(-1, 2, 4)
    v_flat = pool.v_cache(1).view(-1, 2, 4)

    assert torch.equal(k_flat[out_loc.long()], k)
    assert torch.equal(v_flat[out_loc.long()], v)

    mask = torch.ones(8, dtype=torch.bool)
    mask[out_loc.long()] = False
    assert torch.all(k_flat[mask] == -1)
    assert torch.all(v_flat[mask] == -1)


def test_linear_position_maps_to_page_slot() -> None:
    """线性位置 7 = page 1 的第 3 个 slot（page_size=4）。"""
    pool = make_pool()
    pool.k_cache(0).fill_(-1)

    k = torch.full((1, 2, 4), 7.0)
    pool.store_kv(k, k, torch.tensor([7]), layer_id=0)

    assert torch.all(pool.k_cache(0)[1, 3] == 7.0)


def test_layer_isolation() -> None:
    pool = make_pool()
    for layer in range(3):
        pool.k_cache(layer).fill_(-1)
        pool.v_cache(layer).fill_(-1)

    k = torch.ones(1, 2, 4)
    v = torch.full((1, 2, 4), 2.0)
    pool.store_kv(k, v, torch.tensor([5]), layer_id=0)

    assert torch.equal(pool.k_cache(0).view(-1, 2, 4)[5], k[0])
    assert torch.all(pool.k_cache(1) == -1)
    assert torch.all(pool.v_cache(2) == -1)


def main() -> None:
    test_shape_and_properties()
    test_store_kv_across_page_boundary()
    test_linear_position_maps_to_page_slot()
    test_layer_isolation()
    print("ALL PASS")


if __name__ == "__main__":
    main()
