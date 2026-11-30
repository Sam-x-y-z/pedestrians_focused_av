"""COCO-17 and legacy 12-joint skeleton graphs."""
from typing import List, Tuple
import numpy as np

body_parts = [
    'RightArm','LeftArm',
    'RightForeArm','LeftForeArm',
    'RightHand','LeftHand',
    'RightUpLeg','LeftUpLeg',
    'RightLeg','LeftLeg',
    'RightFoot','LeftFoot'
]
# bones_idx: name -> [start_idx, end_idx, length_est]
bones = {
    'RightArm'      : ['RightArm'       , 'RightForeArm', 0.5],
    'LeftArm'       : ['LeftArm'        , 'LeftForeArm' , 0.5],
    'RightForeArm'  : ['RightForeArm'   , 'RightHand'   , 0.5],
    'LeftForeArm'   : ['LeftForeArm'    , 'LeftHand'    , 0.5],
    'RightUpLeg'    : ['RightUpLeg'     , 'RightLeg'    , 0.5],
    'LeftUpLeg'     : ['LeftUpLeg'      , 'LeftLeg'     , 0.5],
    'RightLeg'      : ['RightLeg'       , 'RightFoot'   , 0.5],
    'LeftLeg'       : ['LeftLeg'        , 'LeftFoot'    , 0.5]
}
bones_idx = {i: [body_parts.index(s), body_parts.index(e), l] for i, (s, e, l) in bones.items()}

def get_num_node() -> int:
    return len(body_parts)


def self_links() -> List[Tuple[int, int]]:
    return [(i, i) for i in range(get_num_node())]


def neighbor_links() -> List[Tuple[int, int]]:
    # Use bones_idx to construct undirected neighbor edges
    edges = []
    for _, (s, e, _) in bones_idx.items():
        edges.append((s, e))
        edges.append((e, s))
    return edges


COCO17_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)


def adjacency_matrix(normalize: bool = True, *, num_joints: int = 12) -> np.ndarray:
    """Return adjacency matrix A of shape (V,V).

    If normalize True, perform symmetric normalization D^-1/2 A D^-1/2.
    """
    if num_joints == 17:
        edges = COCO17_EDGES
    elif num_joints == 12:
        edges = neighbor_links()
    else:
        raise ValueError(f"No default skeleton for {num_joints} joints; provide A_norm")
    A = np.eye(num_joints, dtype=np.float32)
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0

    if not normalize:
        return A

    deg = A.sum(axis=1)
    deg[deg == 0] = 1
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt
    return A_norm


__all__ = [
    'body_parts', 'bones_idx', 'get_num_node', 'self_links', 'neighbor_links', 'adjacency_matrix'
]


def resolve_graph(num_joints, A_norm):
    if A_norm is None:
        num_joints = get_num_node() if num_joints is None else num_joints
        return num_joints, adjacency_matrix(num_joints=num_joints)

    A = np.asarray(A_norm)
    if num_joints is None and A.ndim == 2:
        num_joints = A.shape[0]
    if A.ndim != 2 or A.shape != (num_joints, num_joints):
        raise ValueError(f"A_norm shape {A.shape} does not match {num_joints} joints")
    return num_joints, A
