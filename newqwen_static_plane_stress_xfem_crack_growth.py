import os
import warnings

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve


def build_square_mesh(nx, ny, width, height):
    xs = np.linspace(0.0, width, nx)
    ys = np.linspace(0.0, height, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    nodes = np.column_stack([xx.ravel(), yy.ravel()])

    elements = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            n00 = j * nx + i
            n10 = n00 + 1
            n01 = n00 + nx
            n11 = n01 + 1
            elements.append([n00, n10, n11])
            elements.append([n00, n11, n01])

    return nodes, np.asarray(elements, dtype=int), xx, yy


def plane_stress_matrix(E, nu):
    scale = E / (1.0 - nu**2)
    return scale * np.array(
        [
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - nu)],
        ]
    )


def triangle_geometry(xy):
    x1, y1 = xy[0]
    x2, y2 = xy[1]
    x3, y3 = xy[2]
    det_j = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * abs(det_j)
    if area <= 0.0:
        raise ValueError("Degenerate triangle.")

    b = np.array([y2 - y3, y3 - y1, y1 - y2])
    c = np.array([x3 - x2, x1 - x3, x2 - x1])
    grad = np.column_stack([b, c]) / (2.0 * area)
    return area, grad


def barycentric_coordinates(x, xy):
    x1, x2, x3 = xy
    det_t = (x2[1] - x3[1]) * (x1[0] - x3[0]) + (x3[0] - x2[0]) * (x1[1] - x3[1])
    l1 = ((x2[1] - x3[1]) * (x[0] - x3[0]) + (x3[0] - x2[0]) * (x[1] - x3[1])) / det_t
    l2 = ((x3[1] - x1[1]) * (x[0] - x3[0]) + (x1[0] - x3[0]) * (x[1] - x3[1])) / det_t
    l3 = 1.0 - l1 - l2
    return np.array([l1, l2, l3])


def point_in_triangle(point, xy, tol=1.0e-10):
    lam = barycentric_coordinates(point, xy)
    return np.all(lam >= -tol) and np.all(lam <= 1.0 + tol)


def level_sets(points, crack_tip, crack_y):
    phi = points[:, 1] - crack_y
    psi = points[:, 0] - crack_tip[0]
    return phi, psi


def heaviside(point, crack_y):
    return 1.0 if point[1] >= crack_y else -1.0


def branch_functions(point, crack_tip):
    dx = point[0] - crack_tip[0]
    dy = point[1] - crack_tip[1]
    r = np.hypot(dx, dy)
    if r < 1.0e-14:
        r = 1.0e-14
    theta = np.arctan2(dy, dx)
    sr = np.sqrt(r)
    st = np.sin(theta / 2.0)
    ct = np.cos(theta / 2.0)
    s1 = np.sin(theta)
    return np.array(
        [
            sr * st,
            sr * ct,
            sr * st * s1,
            sr * ct * s1,
        ]
    )


def branch_gradients(point, crack_tip, h):
    del h
    dx = point[0] - crack_tip[0]
    dy = point[1] - crack_tip[1]
    r2 = dx**2 + dy**2
    if r2 < 1.0e-24:
        r2 = 1.0e-24
    r = np.sqrt(r2)
    theta = np.arctan2(dy, dx)

    sr = np.sqrt(r)
    if sr < 1.0e-12:
        sr = 1.0e-12

    st = np.sin(theta / 2.0)
    ct = np.cos(theta / 2.0)
    s1 = np.sin(theta)
    c1 = np.cos(theta)

    dr_dx = dx / r
    dr_dy = dy / r
    dtheta_dx = -dy / r2
    dtheta_dy = dx / r2
    dsr_dr = 0.5 / sr

    dsr_dx = dsr_dr * dr_dx
    dsr_dy = dsr_dr * dr_dy
    dst_dx = 0.5 * ct * dtheta_dx
    dst_dy = 0.5 * ct * dtheta_dy
    dct_dx = -0.5 * st * dtheta_dx
    dct_dy = -0.5 * st * dtheta_dy
    ds1_dx = c1 * dtheta_dx
    ds1_dy = c1 * dtheta_dy

    grad = np.zeros((4, 2))
    grad[0, 0] = dsr_dx * st + sr * dst_dx
    grad[0, 1] = dsr_dy * st + sr * dst_dy

    grad[1, 0] = dsr_dx * ct + sr * dct_dx
    grad[1, 1] = dsr_dy * ct + sr * dct_dy

    grad[2, 0] = dsr_dx * st * s1 + sr * dst_dx * s1 + sr * st * ds1_dx
    grad[2, 1] = dsr_dy * st * s1 + sr * dst_dy * s1 + sr * st * ds1_dy

    grad[3, 0] = dsr_dx * ct * s1 + sr * dct_dx * s1 + sr * ct * ds1_dx
    grad[3, 1] = dsr_dy * ct * s1 + sr * dct_dy * s1 + sr * ct * ds1_dy
    return grad


def triangle_intersects_crack_segment(xy, crack_tip, crack_y, tol=1.0e-12):
    x_tip = crack_tip[0]

    for a in range(3):
        p0 = xy[a]
        p1 = xy[(a + 1) % 3]
        y0 = p0[1] - crack_y
        y1 = p1[1] - crack_y

        if abs(y0) < tol and p0[0] <= x_tip + tol:
            return True
        if abs(y1) < tol and p1[0] <= x_tip + tol:
            return True

        if y0 * y1 < -tol:
            t = (crack_y - p0[1]) / (p1[1] - p0[1])
            x_cross = p0[0] + t * (p1[0] - p0[0])
            if x_cross <= x_tip + tol:
                return True

    return False


def classify_enrichment(nodes, elements, crack_tip, crack_y, tip_radius):
    split_elements = []
    tip_elements = []

    for e, elem in enumerate(elements):
        xy = nodes[elem]
        phi, _ = level_sets(xy, crack_tip, crack_y)
        contains_tip = point_in_triangle(crack_tip, xy)
        centroid = np.mean(xy, axis=0)
        centroid_dist = np.linalg.norm(centroid - crack_tip)
        near_tip = centroid_dist < tip_radius
        intersects_crack = triangle_intersects_crack_segment(xy, crack_tip, crack_y)
        spans_crack_faces = np.min(phi) < -1.0e-12 and np.max(phi) > 1.0e-12

        if contains_tip or near_tip:
            tip_elements.append(e)
        elif intersects_crack and spans_crack_faces:
            split_elements.append(e)

    tip_nodes = sorted({node for e in tip_elements for node in elements[e]})
    split_nodes = sorted({node for e in split_elements for node in elements[e] if node not in tip_nodes})

    return {
        "split_elements": np.asarray(split_elements, dtype=int),
        "tip_elements": np.asarray(tip_elements, dtype=int),
        "split_nodes": split_nodes,
        "tip_nodes": tip_nodes,
    }


def build_dof_manager(n_nodes, split_nodes, tip_nodes):
    base = 2 * n_nodes
    h_dofs = {}
    tip_dofs = {}
    cursor = base

    for node in split_nodes:
        h_dofs[node] = np.array([cursor, cursor + 1], dtype=int)
        cursor += 2

    for node in tip_nodes:
        tip_dofs[node] = np.arange(cursor, cursor + 8, dtype=int)
        cursor += 8

    return {
        "base_dofs": base,
        "h_dofs": h_dofs,
        "tip_dofs": tip_dofs,
        "total_dofs": cursor,
    }


def triangle_quadrature_points(xy):
    bary = np.array(
        [
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        ]
    )
    area, _ = triangle_geometry(xy)
    weight = area / 3.0
    points = bary @ xy
    return points, np.full(3, weight), bary


def deduplicate_polygon(points, tol=1.0e-12):
    unique = []
    for p in points:
        if not unique or np.linalg.norm(p - unique[-1]) > tol:
            unique.append(p)
    if len(unique) > 1 and np.linalg.norm(unique[0] - unique[-1]) <= tol:
        unique.pop()
    return unique


def clip_polygon_horizontal(polygon, crack_y, keep_upper, tol=1.0e-12):
    clipped = []
    n = len(polygon)
    if n == 0:
        return clipped

    for i in range(n):
        p0 = polygon[i]
        p1 = polygon[(i + 1) % n]
        d0 = p0[1] - crack_y
        d1 = p1[1] - crack_y
        inside0 = d0 >= -tol if keep_upper else d0 <= tol
        inside1 = d1 >= -tol if keep_upper else d1 <= tol

        if inside0:
            clipped.append(p0)

        if d0 * d1 < -tol**2:
            t = (crack_y - p0[1]) / (p1[1] - p0[1])
            px = p0[0] + t * (p1[0] - p0[0])
            clipped.append(np.array([px, crack_y]))
        elif abs(d0) <= tol and abs(d1) > tol and inside1 != inside0:
            clipped.append(np.array([p0[0], crack_y]))
        elif abs(d1) <= tol and inside1 and not inside0:
            clipped.append(np.array([p1[0], crack_y]))

    return deduplicate_polygon(clipped, tol=tol)


def triangulate_polygon(polygon, tol=1.0e-12):
    if len(polygon) < 3:
        return []

    tris = []
    p0 = polygon[0]
    for i in range(1, len(polygon) - 1):
        tri = np.array([p0, polygon[i], polygon[i + 1]], dtype=float)
        det_j = (
            (tri[1, 0] - tri[0, 0]) * (tri[2, 1] - tri[0, 1])
            - (tri[2, 0] - tri[0, 0]) * (tri[1, 1] - tri[0, 1])
        )
        area = 0.5 * abs(det_j)
        if area > tol:
            tris.append(tri)
    return tris


def split_element_quadrature_points(xy, crack_y):
    polygon = [xy[0], xy[1], xy[2]]
    upper = triangulate_polygon(clip_polygon_horizontal(polygon, crack_y, keep_upper=True))
    lower = triangulate_polygon(clip_polygon_horizontal(polygon, crack_y, keep_upper=False))

    q_points = []
    q_weights = []
    bary_parent = []

    for subtri in upper + lower:
        pts, weights, _ = triangle_quadrature_points(subtri)
        for qp, w in zip(pts, weights):
            q_points.append(qp)
            q_weights.append(w)
            bary_parent.append(barycentric_coordinates(qp, xy))

    return np.asarray(q_points), np.asarray(q_weights), np.asarray(bary_parent)


def refined_triangle_quadrature_points(xy, split_point=None):
    subtris = []

    if split_point is not None and point_in_triangle(split_point, xy):
        for i in range(3):
            subtri = np.array([split_point, xy[i], xy[(i + 1) % 3]], dtype=float)
            det_j = (
                (subtri[1, 0] - subtri[0, 0]) * (subtri[2, 1] - subtri[0, 1])
                - (subtri[2, 0] - subtri[0, 0]) * (subtri[1, 1] - subtri[0, 1])
            )
            if 0.5 * abs(det_j) > 1.0e-12:
                subtris.append(subtri)
    else:
        centroid = np.mean(xy, axis=0)
        for i in range(3):
            subtri = np.array([centroid, xy[i], xy[(i + 1) % 3]], dtype=float)
            det_j = (
                (subtri[1, 0] - subtri[0, 0]) * (subtri[2, 1] - subtri[0, 1])
                - (subtri[2, 0] - subtri[0, 0]) * (subtri[1, 1] - subtri[0, 1])
            )
            if 0.5 * abs(det_j) > 1.0e-12:
                subtris.append(subtri)

    q_points = []
    q_weights = []
    bary_parent = []
    for subtri in subtris:
        pts, weights, _ = triangle_quadrature_points(subtri)
        for qp, w in zip(pts, weights):
            q_points.append(qp)
            q_weights.append(w)
            bary_parent.append(barycentric_coordinates(qp, xy))

    return np.asarray(q_points), np.asarray(q_weights), np.asarray(bary_parent)


def element_enriched_stiffness(elem, nodes, D, thickness, crack_tip, crack_y, dof_manager, grad_step):
    xy = nodes[elem]
    area, grad = triangle_geometry(xy)
    phi, _ = level_sets(xy, crack_tip, crack_y)
    intersects_crack = triangle_intersects_crack_segment(xy, crack_tip, crack_y)
    spans_crack_faces = np.min(phi) < -1.0e-12 and np.max(phi) > 1.0e-12
    contains_tip = point_in_triangle(crack_tip, xy)
    centroid_dist = np.linalg.norm(np.mean(xy, axis=0) - crack_tip)
    edge_lengths = np.array(
        [
            np.linalg.norm(xy[1] - xy[0]),
            np.linalg.norm(xy[2] - xy[1]),
            np.linalg.norm(xy[0] - xy[2]),
        ]
    )
    local_h = np.max(edge_lengths)

    if contains_tip:
        q_points, q_weights, bary = refined_triangle_quadrature_points(xy, split_point=crack_tip)
    elif centroid_dist < 1.5 * local_h:
        q_points, q_weights, bary = refined_triangle_quadrature_points(xy)
    elif intersects_crack and spans_crack_faces:
        q_points, q_weights, bary = split_element_quadrature_points(xy, crack_y)
    else:
        q_points, q_weights, bary = triangle_quadrature_points(xy)

    std_dofs = []
    local_types = []
    local_data = []

    for node in elem:
        std = np.array([2 * node, 2 * node + 1], dtype=int)
        std_dofs.extend(std.tolist())
        local_types.append(("std", node))
        local_data.append(std)

    for node in elem:
        h_map = dof_manager["h_dofs"].get(node)
        if h_map is not None:
            local_types.append(("H", node))
            local_data.append(h_map)

    for node in elem:
        tip_map = dof_manager["tip_dofs"].get(node)
        if tip_map is not None:
            for alpha in range(4):
                local_types.append(("tip", node, alpha))
                local_data.append(tip_map[2 * alpha: 2 * alpha + 2])

    elem_dofs = np.concatenate(local_data)
    nloc = len(elem_dofs)
    Ke = np.zeros((nloc, nloc))

    H_nodes = {node: heaviside(nodes[node], crack_y) for node in elem}
    F_nodes = {node: branch_functions(nodes[node], crack_tip) for node in elem}

    for qp, w, lam in zip(q_points, q_weights, bary):
        B_blocks = []
        H_q = heaviside(qp, crack_y)
        F_q = branch_functions(qp, crack_tip)
        dF_q = branch_gradients(qp, crack_tip, grad_step)

        for entry in local_types:
            if entry[0] == "std":
                node = entry[1]
                a = np.where(elem == node)[0][0]
                dnx, dny = grad[a]
                B = np.array(
                    [
                        [dnx, 0.0],
                        [0.0, dny],
                        [dny, dnx],
                    ]
                )
                B_blocks.append(B)
            elif entry[0] == "H":
                node = entry[1]
                a = np.where(elem == node)[0][0]
                N = lam[a]
                dnx, dny = grad[a]
                enrich = H_q - H_nodes[node]
                gx = dnx * enrich
                gy = dny * enrich
                B = np.array(
                    [
                        [gx, 0.0],
                        [0.0, gy],
                        [gy, gx],
                    ]
                )
                B_blocks.append(B)
            else:
                node, alpha = entry[1], entry[2]
                a = np.where(elem == node)[0][0]
                N = lam[a]
                dnx, dny = grad[a]
                enrich = F_q[alpha] - F_nodes[node][alpha]
                gx = dnx * enrich + N * dF_q[alpha, 0]
                gy = dny * enrich + N * dF_q[alpha, 1]
                B = np.array(
                    [
                        [gx, 0.0],
                        [0.0, gy],
                        [gy, gx],
                    ]
                )
                B_blocks.append(B)

        Bmat = np.hstack(B_blocks)
        Ke += thickness * w * (Bmat.T @ D @ Bmat)

    return elem_dofs, 0.5 * (Ke + Ke.T)


def assemble_system(nodes, elements, D, thickness, crack_tip, crack_y, dof_manager, grad_step):
    rows = []
    cols = []
    data = []

    for elem in elements:
        elem_dofs, Ke = element_enriched_stiffness(
            elem, nodes, D, thickness, crack_tip, crack_y, dof_manager, grad_step
        )
        for a_local, a_global in enumerate(elem_dofs):
            for b_local, b_global in enumerate(elem_dofs):
                value = Ke[a_local, b_local]
                if value != 0.0:
                    rows.append(a_global)
                    cols.append(b_global)
                    data.append(value)

    ndof = dof_manager["total_dofs"]
    return csc_matrix((data, (rows, cols)), shape=(ndof, ndof))


def build_dirichlet_bc(nodes, width, height, uy_top, uy_bottom):
    tol = 1.0e-12
    bc = {}
    for node_id, (_, y) in enumerate(nodes):
        if abs(y) < tol:
            bc[2 * node_id + 1] = uy_bottom
        elif abs(y - height) < tol:
            bc[2 * node_id + 1] = uy_top

    left_bottom = np.argmin(np.sum((nodes - np.array([0.0, 0.0])) ** 2, axis=1))
    left_top = np.argmin(np.sum((nodes - np.array([0.0, height])) ** 2, axis=1))
    bc[2 * left_bottom] = 0.0
    bc[2 * left_top] = 0.0
    return bc


def extend_enriched_dirichlet_bc(bc, nodes, dof_manager, width, height):
    tol = 1.0e-12
    constrained_nodes = set()

    for node_id, (x, y) in enumerate(nodes):
        if abs(y) < tol or abs(y - height) < tol:
            constrained_nodes.add(node_id)

    left_bottom = np.argmin(np.sum((nodes - np.array([0.0, 0.0])) ** 2, axis=1))
    left_top = np.argmin(np.sum((nodes - np.array([0.0, height])) ** 2, axis=1))
    constrained_nodes.add(int(left_bottom))
    constrained_nodes.add(int(left_top))

    for node in constrained_nodes:
        h_dofs = dof_manager["h_dofs"].get(node)
        if h_dofs is not None:
            for dof in h_dofs:
                bc[int(dof)] = 0.0

        tip_dofs = dof_manager["tip_dofs"].get(node)
        if tip_dofs is not None:
            for dof in tip_dofs:
                bc[int(dof)] = 0.0

    return bc


def solve_sparse(K, rhs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        x = spsolve(K.tocsc(), rhs)
    if not np.all(np.isfinite(x)):
        raise MatrixRankWarning("non-finite sparse solution")
    return x


def apply_dirichlet(K, f, bc):
    ndof = K.shape[0]
    all_dofs = np.arange(ndof)
    fixed = np.asarray(sorted(bc.keys()), dtype=int)
    free = np.setdiff1d(all_dofs, fixed)
    Kff = K[free][:, free].tocsc()

    row_activity = np.diff(Kff.indptr)
    active_mask = row_activity > 0
    if not np.all(active_mask):
        inactive = free[~active_mask]
        print(f"Pruning inactive DOFs: {inactive.tolist()}")
        free = free[active_mask]
        Kff = K[free][:, free].tocsc()

    u = np.zeros(ndof)
    for dof, value in bc.items():
        u[dof] = value

    rhs = f[free] - K[free][:, fixed] @ u[fixed]
    uf = solve_sparse(Kff, rhs)
    u[free] = uf
    return u, free, fixed


def evaluate_displacement_at_point(point, elem, nodes, ue_std, ue_h, ue_tip, crack_tip, crack_y, h_nodes, tip_nodes):
    xy = nodes[elem]
    lam = barycentric_coordinates(point, xy)
    uq = np.zeros(2)
    H_q = heaviside(point, crack_y)
    F_q = branch_functions(point, crack_tip)

    for a, node in enumerate(elem):
        N = lam[a]
        uq += N * ue_std[node]
        if node in h_nodes:
            uq += N * (H_q - h_nodes[node]) * ue_h[node]
        if node in tip_nodes:
            for alpha in range(4):
                uq += N * (F_q[alpha] - tip_nodes[node][alpha]) * ue_tip[node][alpha]
    return uq


def element_stress_centroids(u, nodes, elements, D, crack_tip, crack_y, dof_manager, grad_step):
    stresses = np.zeros((len(elements), 3))
    von_mises = np.zeros(len(elements))
    centroids = np.zeros((len(elements), 2))
    h_nodes = {node: heaviside(nodes[node], crack_y) for node in dof_manager["h_dofs"]}
    tip_nodes = {node: branch_functions(nodes[node], crack_tip) for node in dof_manager["tip_dofs"]}

    for e, elem in enumerate(elements):
        xy = nodes[elem]
        area, grad = triangle_geometry(xy)
        qp = np.mean(xy, axis=0)
        lam = np.full(3, 1.0 / 3.0)
        H_q = heaviside(qp, crack_y)
        F_q = branch_functions(qp, crack_tip)
        dF_q = branch_gradients(qp, crack_tip, grad_step)

        ue_std = {node: u[2 * node: 2 * node + 2] for node in elem}
        strain = np.zeros(3)

        for a, node in enumerate(elem):
            dnx, dny = grad[a]
            B = np.array([[dnx, 0.0], [0.0, dny], [dny, dnx]])
            strain += B @ ue_std[node]

            if node in dof_manager["h_dofs"]:
                enrich = H_q - h_nodes[node]
                Bh = np.array(
                    [
                        [dnx * enrich, 0.0],
                        [0.0, dny * enrich],
                        [dny * enrich, dnx * enrich],
                    ]
                )
                hdof = dof_manager["h_dofs"][node]
                strain += Bh @ u[hdof]

            if node in dof_manager["tip_dofs"]:
                tdof = dof_manager["tip_dofs"][node]
                for alpha in range(4):
                    enrich = F_q[alpha] - tip_nodes[node][alpha]
                    gx = dnx * enrich + lam[a] * dF_q[alpha, 0]
                    gy = dny * enrich + lam[a] * dF_q[alpha, 1]
                    Bt = np.array([[gx, 0.0], [0.0, gy], [gy, gx]])
                    strain += Bt @ u[tdof[2 * alpha: 2 * alpha + 2]]

        stress = D @ strain
        stresses[e] = stress
        sx, sy, txy = stress
        von_mises[e] = np.sqrt(max(sx**2 - sx * sy + sy**2 + 3.0 * txy**2, 0.0))
        centroids[e] = qp

    return stresses, von_mises, centroids


def crack_opening_samples(u, nodes, elements, crack_tip, crack_y, dof_manager, n_samples):
    h_nodes = {node: heaviside(nodes[node], crack_y) for node in dof_manager["h_dofs"]}
    tip_nodes = {node: branch_functions(nodes[node], crack_tip) for node in dof_manager["tip_dofs"]}
    ue_h = {node: u[dofs] for node, dofs in dof_manager["h_dofs"].items()}
    ue_tip = {}
    for node, dofs in dof_manager["tip_dofs"].items():
        ue_tip[node] = [u[dofs[2 * a: 2 * a + 2]] for a in range(4)]

    xs = np.linspace(0.05 * crack_tip[0], 0.98 * crack_tip[0], n_samples)
    eps = 1.0e-5
    cod = []

    for x in xs:
        p_up = np.array([x, crack_y + eps])
        p_dn = np.array([x, crack_y - eps])
        u_up = None
        u_dn = None

        for elem in elements:
            xy = nodes[elem]
            if u_up is None and point_in_triangle(p_up, xy):
                ue_std = {node: u[2 * node: 2 * node + 2] for node in elem}
                u_up = evaluate_displacement_at_point(
                    p_up, elem, nodes, ue_std, ue_h, ue_tip, crack_tip, crack_y, h_nodes, tip_nodes
                )
            if u_dn is None and point_in_triangle(p_dn, xy):
                ue_std = {node: u[2 * node: 2 * node + 2] for node in elem}
                u_dn = evaluate_displacement_at_point(
                    p_dn, elem, nodes, ue_std, ue_h, ue_tip, crack_tip, crack_y, h_nodes, tip_nodes
                )
            if u_up is not None and u_dn is not None:
                break

        if u_up is not None and u_dn is not None:
            cod.append([x, u_up[1] - u_dn[1]])

    return np.asarray(cod)


def estimate_mode_i_from_cod(cod, crack_tip_x, E, nu):
    if len(cod) < 4:
        return {
            "n_fit": 0,
            "K_I_mean": 0.0,
            "K_I_std": 0.0,
            "J": 0.0,
            "cod_fit_rel_l2": 0.0,
            "r_min": 0.0,
            "r_max": 0.0,
        }

    r = crack_tip_x - cod[:, 0]
    valid = r > 1.0e-12
    r = r[valid]
    cod_vals = cod[valid, 1]
    if len(r) < 4:
        return {
            "n_fit": 0,
            "K_I_mean": 0.0,
            "K_I_std": 0.0,
            "J": 0.0,
            "cod_fit_rel_l2": 0.0,
            "r_min": 0.0,
            "r_max": 0.0,
        }

    order = np.argsort(r)
    r = r[order]
    cod_vals = cod_vals[order]

    i0 = max(0, int(0.15 * len(r)))
    i1 = max(i0 + 3, int(0.65 * len(r)))
    r_fit = r[i0:i1]
    cod_fit = cod_vals[i0:i1]

    G = E / (2.0 * (1.0 + nu))
    kappa = (3.0 - nu) / (1.0 + nu)
    denom = (kappa + 1.0) * np.sqrt(r_fit / (2.0 * np.pi))
    K_samples = cod_fit * G / denom
    K_I_mean = float(np.mean(K_samples))
    K_I_std = float(np.std(K_samples))

    cod_model = (K_I_mean / G) * (kappa + 1.0) * np.sqrt(r_fit / (2.0 * np.pi))
    rel_l2 = float(np.linalg.norm(cod_model - cod_fit) / max(np.linalg.norm(cod_fit), 1.0e-16))
    J = float(K_I_mean**2 / E)

    return {
        "n_fit": len(r_fit),
        "K_I_mean": K_I_mean,
        "K_I_std": K_I_std,
        "J": J,
        "cod_fit_rel_l2": rel_l2,
        "r_min": float(np.min(r_fit)),
        "r_max": float(np.max(r_fit)),
    }


def summarize_result(nodes, elements, u, von_mises, free, enrich, cod, crack_tip_x, E, nu):
    std_u = u[: 2 * len(nodes)].reshape(-1, 2)
    disp_norm = np.linalg.norm(std_u, axis=1)
    fracture = estimate_mode_i_from_cod(cod, crack_tip_x, E, nu)
    summary = {
        "nodes": len(nodes),
        "elements": len(elements),
        "std_dofs": 2 * len(nodes),
        "total_dofs": len(u),
        "free_dofs": len(free),
        "split_nodes": len(enrich["split_nodes"]),
        "tip_nodes": len(enrich["tip_nodes"]),
        "split_elements": len(enrich["split_elements"]),
        "tip_elements": len(enrich["tip_elements"]),
        "umax": float(np.max(disp_norm)),
        "uy_min": float(np.min(std_u[:, 1])),
        "uy_max": float(np.max(std_u[:, 1])),
        "vm_max": float(np.max(von_mises)),
        "vm_mean": float(np.mean(von_mises)),
        "cod_tip": float(cod[-1, 1]) if len(cod) else 0.0,
        "K_I": fracture["K_I_mean"],
        "K_I_std": fracture["K_I_std"],
        "J": fracture["J"],
        "cod_fit_rel_l2": fracture["cod_fit_rel_l2"],
        "fit_points": fracture["n_fit"],
        "fit_r_min": fracture["r_min"],
        "fit_r_max": fracture["r_max"],
    }
    return summary


def print_summary(summary):
    print(
        "XFEM crack summary: "
        f"nodes={summary['nodes']}, elems={summary['elements']}, "
        f"std_dofs={summary['std_dofs']}, total_dofs={summary['total_dofs']} (free={summary['free_dofs']}), "
        f"split_nodes={summary['split_nodes']}, tip_nodes={summary['tip_nodes']}, "
        f"split_elems={summary['split_elements']}, tip_elems={summary['tip_elements']}, "
        f"|u|_max={summary['umax']:.4e}, "
        f"uy=[{summary['uy_min']:.4e}, {summary['uy_max']:.4e}], "
        f"vonMises_max={summary['vm_max']:.4e}, vonMises_mean={summary['vm_mean']:.4e}, "
        f"COD_tip={summary['cod_tip']:.4e}, "
        f"K_I={summary['K_I']:.4e}, K_I_std={summary['K_I_std']:.4e}, "
        f"J={summary['J']:.4e}, COD_fit_rel_L2={summary['cod_fit_rel_l2']:.4e}, "
        f"fit_points={summary['fit_points']}, "
        f"fit_r=[{summary['fit_r_min']:.4e}, {summary['fit_r_max']:.4e}]"
    )


def print_enrichment_details(enrich):
    split_nodes = enrich["split_nodes"]
    tip_nodes = enrich["tip_nodes"]
    split_elements = enrich["split_elements"]
    tip_elements = enrich["tip_elements"]

    print(
        "XFEM enrichment counts: "
        f"split_nodes={len(split_nodes)}, tip_nodes={len(tip_nodes)}, "
        f"split_elements={len(split_elements)}, tip_elements={len(tip_elements)}"
    )

    if len(split_nodes):
        print(f"XFEM split node ids: {split_nodes}")
    else:
        print("XFEM split node ids: []")

    if len(tip_nodes):
        print(f"XFEM tip node ids: {tip_nodes}")
    else:
        print("XFEM tip node ids: []")

    if len(split_elements):
        print(f"XFEM split element ids: {split_elements.tolist()}")
    else:
        print("XFEM split element ids: []")

    if len(tip_elements):
        print(f"XFEM tip element ids: {tip_elements.tolist()}")
    else:
        print("XFEM tip element ids: []")


def plot_results(nodes, elements, u, von_mises, cod, crack_tip, crack_y, enrich, out_path):
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    scale = float(os.environ.get("XFEM_PLOT_SCALE", "1.0"))
    disp = u[: 2 * len(nodes)].reshape(-1, 2)
    deformed = nodes + scale * disp

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    tri0 = mtri.Triangulation(nodes[:, 0], nodes[:, 1], elements)
    axes[0].triplot(tri0, color="0.55", lw=0.55)
    axes[0].plot([0.0, crack_tip[0]], [crack_y, crack_y], color="crimson", lw=2.0)
    if enrich["split_nodes"]:
        pts = nodes[enrich["split_nodes"]]
        axes[0].scatter(pts[:, 0], pts[:, 1], s=22, color="orange", label="H")
    if enrich["tip_nodes"]:
        pts = nodes[enrich["tip_nodes"]]
        axes[0].scatter(pts[:, 0], pts[:, 1], s=28, color="royalblue", label="tip")
    axes[0].set_title("XFEM enrichment map")
    axes[0].set_aspect("equal")
    axes[0].legend(loc="upper right", fontsize=8)

    tri1 = mtri.Triangulation(deformed[:, 0], deformed[:, 1], elements)
    tpc = axes[1].tripcolor(tri1, facecolors=von_mises, cmap="magma", edgecolors="k", linewidth=0.2)
    fig.colorbar(tpc, ax=axes[1], shrink=0.85, label="von Mises")
    axes[1].set_title(f"Deformed, scale={scale:g}")
    axes[1].set_aspect("equal")

    if len(cod):
        axes[2].plot(cod[:, 0], cod[:, 1], "o-", color="navy", lw=1.8, ms=4.0)
    axes[2].set_title("Crack opening displacement")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("COD")
    axes[2].grid(True, alpha=0.3)

    for ax in axes[:2]:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    print(f"Saved figure to {out_path}")


def save_state(path, nodes, elements, u, stresses, von_mises, cod, enrich, summary):
    np.savez_compressed(
        path,
        nodes=nodes,
        elements=elements,
        u=u,
        stresses=stresses,
        von_mises=von_mises,
        cod=cod,
        split_nodes=np.asarray(enrich["split_nodes"], dtype=int),
        tip_nodes=np.asarray(enrich["tip_nodes"], dtype=int),
        split_elements=enrich["split_elements"],
        tip_elements=enrich["tip_elements"],
        summary_keys=np.asarray(list(summary.keys())),
        summary_values=np.asarray(list(summary.values()), dtype=float),
    )
    print(f"Saved state to {path}")


def solve_xfem_static_crack(nx, ny, width, height, crack_length, thickness, E, nu, uy_top, uy_bottom):
    nodes, elements, xx, yy = build_square_mesh(nx, ny, width, height)
    h_char = min(width / max(nx - 1, 1), height / max(ny - 1, 1))
    crack_offset = float(os.environ.get("XFEM_CRACK_OFFSET", "0.23"))
    crack_y = 0.5 * height + crack_offset * h_char
    crack_y = min(max(crack_y, 1.5 * h_char), height - 1.5 * h_char)
    crack_tip = np.array([crack_length, crack_y])
    tip_radius = float(os.environ.get("XFEM_TIP_RADIUS", str(2.5 * h_char)))
    grad_step = float(os.environ.get("XFEM_BRANCH_GRAD_H", str(0.15 * h_char)))

    enrich = classify_enrichment(nodes, elements, crack_tip, crack_y, tip_radius)
    dof_manager = build_dof_manager(len(nodes), enrich["split_nodes"], enrich["tip_nodes"])
    D = plane_stress_matrix(E, nu)
    K = assemble_system(nodes, elements, D, thickness, crack_tip, crack_y, dof_manager, grad_step)
    f = np.zeros(dof_manager["total_dofs"])
    bc = build_dirichlet_bc(nodes, width, height, uy_top, uy_bottom)
    bc = extend_enriched_dirichlet_bc(bc, nodes, dof_manager, width, height)
    u, free, fixed = apply_dirichlet(K, f, bc)

    stresses, von_mises, centroids = element_stress_centroids(
        u, nodes, elements, D, crack_tip, crack_y, dof_manager, grad_step
    )
    cod = crack_opening_samples(
        u,
        nodes,
        elements,
        crack_tip,
        crack_y,
        dof_manager,
        int(os.environ.get("XFEM_COD_SAMPLES", "25")),
    )
    summary = summarize_result(nodes, elements, u, von_mises, free, enrich, cod, crack_tip[0], E, nu)

    return {
        "nodes": nodes,
        "elements": elements,
        "u": u,
        "stresses": stresses,
        "von_mises": von_mises,
        "centroids": centroids,
        "cod": cod,
        "summary": summary,
        "enrich": enrich,
        "crack_tip": crack_tip,
        "crack_y": crack_y,
    }


def run_xfem_static_crack():
    width = float(os.environ.get("XFEM_WIDTH", "1.0"))
    height = float(os.environ.get("XFEM_HEIGHT", "1.0"))
    nx = int(os.environ.get("XFEM_NX", "41"))
    ny = int(os.environ.get("XFEM_NY", "21"))
    crack_length = float(os.environ.get("XFEM_CRACK_LENGTH", "0.35"))
    thickness = float(os.environ.get("XFEM_THICKNESS", "0.01"))
    E = float(os.environ.get("XFEM_E", "2.1e11"))
    nu = float(os.environ.get("XFEM_NU", "0.30"))
    uy_top = float(os.environ.get("XFEM_UY_TOP", "5.0e-4"))
    uy_bottom = float(os.environ.get("XFEM_UY_BOTTOM", "-5.0e-4"))
    return solve_xfem_static_crack(nx, ny, width, height, crack_length, thickness, E, nu, uy_top, uy_bottom)


def parse_mesh_list(text):
    meshes = []
    for chunk in text.split(","):
        item = chunk.strip().lower()
        if not item:
            continue
        if "x" not in item:
            raise ValueError(f"Invalid mesh spec '{chunk}'. Expected form NXxNY.")
        nx_str, ny_str = item.split("x", 1)
        meshes.append((int(nx_str), int(ny_str)))
    if not meshes:
        raise ValueError("Empty mesh list.")
    return meshes


def save_convergence_table(records, path):
    header = "nx,ny,nodes,elements,total_dofs,split_nodes,tip_nodes,K_I,K_I_std,J,COD_fit_rel_L2,COD_tip\n"
    with open(path, "w", encoding="ascii") as f:
        f.write(header)
        for rec in records:
            s = rec["summary"]
            f.write(
                f"{rec['nx']},{rec['ny']},{s['nodes']},{s['elements']},{s['total_dofs']},"
                f"{s['split_nodes']},{s['tip_nodes']},{s['K_I']:.10e},{s['K_I_std']:.10e},"
                f"{s['J']:.10e},{s['cod_fit_rel_l2']:.10e},{s['cod_tip']:.10e}\n"
            )
    print(f"Saved convergence table to {path}")


def plot_convergence(records, path):
    import matplotlib.pyplot as plt

    total_dofs = np.array([rec["summary"]["total_dofs"] for rec in records], dtype=float)
    K_I = np.array([rec["summary"]["K_I"] for rec in records], dtype=float)
    J = np.array([rec["summary"]["J"] for rec in records], dtype=float)
    err = np.array([rec["summary"]["cod_fit_rel_l2"] for rec in records], dtype=float)

    labels = [f"{rec['nx']}x{rec['ny']}" for rec in records]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(total_dofs, K_I, "o-", color="navy", lw=1.8, ms=5)
    axes[0].set_title("K_I convergence")
    axes[0].set_xlabel("total DOFs")
    axes[0].set_ylabel("K_I")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(total_dofs, J, "o-", color="darkgreen", lw=1.8, ms=5)
    axes[1].set_title("J convergence")
    axes[1].set_xlabel("total DOFs")
    axes[1].set_ylabel("J")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(total_dofs, err, "o-", color="crimson", lw=1.8, ms=5)
    axes[2].set_title("COD fit relative L2")
    axes[2].set_xlabel("total DOFs")
    axes[2].set_ylabel("relative error")
    axes[2].grid(True, alpha=0.3)

    for ax, vals in zip(axes, [K_I, J, err]):
        for x, y, label in zip(total_dofs, vals, labels):
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    print(f"Saved convergence figure to {path}")


def run_xfem_convergence_scan():
    width = float(os.environ.get("XFEM_WIDTH", "1.0"))
    height = float(os.environ.get("XFEM_HEIGHT", "1.0"))
    crack_length = float(os.environ.get("XFEM_CRACK_LENGTH", "0.35"))
    thickness = float(os.environ.get("XFEM_THICKNESS", "0.01"))
    E = float(os.environ.get("XFEM_E", "2.1e11"))
    nu = float(os.environ.get("XFEM_NU", "0.30"))
    uy_top = float(os.environ.get("XFEM_UY_TOP", "5.0e-4"))
    uy_bottom = float(os.environ.get("XFEM_UY_BOTTOM", "-5.0e-4"))
    mesh_text = os.environ.get("XFEM_SCAN_MESHES", "21x11,31x16,41x21,51x26")
    meshes = parse_mesh_list(mesh_text)

    records = []
    for nx, ny in meshes:
        print(f"\nRunning XFEM mesh {nx}x{ny}")
        result = solve_xfem_static_crack(nx, ny, width, height, crack_length, thickness, E, nu, uy_top, uy_bottom)
        print_summary(result["summary"])
        records.append({"nx": nx, "ny": ny, "summary": result["summary"]})

    table_path = os.environ.get("XFEM_SCAN_TABLE", "xfem_convergence_scan.csv")
    fig_path = os.environ.get("XFEM_SCAN_FIGURE", "xfem_convergence_scan.png")
    save_convergence_table(records, table_path)
    plot_convergence(records, fig_path)
    return records


def save_growth_table(records, path):
    header = "step,growth_event,load_scale,crack_length,K_I,K_I_std,J,COD_fit_rel_L2,COD_tip,split_nodes,tip_nodes\n"
    with open(path, "w", encoding="ascii") as f:
        f.write(header)
        for rec in records:
            s = rec["summary"]
            f.write(
                f"{rec['step']},{rec.get('growth_event', 0)},{rec.get('load_scale', 1.0):.10e},"
                f"{rec['crack_length']:.10e},{s['K_I']:.10e},{s['K_I_std']:.10e},"
                f"{s['J']:.10e},{s['cod_fit_rel_l2']:.10e},{s['cod_tip']:.10e},"
                f"{s['split_nodes']},{s['tip_nodes']}\n"
            )
    print(f"Saved growth table to {path}")


def plot_growth_history(records, path):
    import matplotlib.pyplot as plt

    a = np.array([rec["crack_length"] for rec in records], dtype=float)
    K_I = np.array([rec["summary"]["K_I"] for rec in records], dtype=float)
    J = np.array([rec["summary"]["J"] for rec in records], dtype=float)
    cod_tip = np.array([rec["summary"]["cod_tip"] for rec in records], dtype=float)
    steps = np.array([rec["step"] for rec in records], dtype=int)
    load_scale = np.array([rec.get("load_scale", 1.0) for rec in records], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    axes[0].plot(a, K_I, "o-", color="navy", lw=1.8, ms=5)
    axes[0].set_title("K_I vs crack length")
    axes[0].set_xlabel("crack length a")
    axes[0].set_ylabel("K_I")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(a, J, "o-", color="darkgreen", lw=1.8, ms=5)
    axes[1].set_title("J vs crack length")
    axes[1].set_xlabel("crack length a")
    axes[1].set_ylabel("J")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(a, cod_tip, "o-", color="crimson", lw=1.8, ms=5)
    axes[2].set_title("COD tip vs crack length")
    axes[2].set_xlabel("crack length a")
    axes[2].set_ylabel("COD tip")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(steps, load_scale, "o-", color="black", lw=1.8, ms=5)
    axes[3].set_title("Load scale history")
    axes[3].set_xlabel("load step id")
    axes[3].set_ylabel("load scale")
    axes[3].grid(True, alpha=0.3)

    for ax, vals in zip(axes[:3], [K_I, J, cod_tip]):
        for x, y, step in zip(a, vals, steps):
            ax.annotate(f"{step}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)

    for x, y, step in zip(steps, load_scale, steps):
        axes[3].annotate(f"{step}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    print(f"Saved growth figure to {path}")


def run_xfem_crack_growth():
    width = float(os.environ.get("XFEM_WIDTH", "1.0"))
    height = float(os.environ.get("XFEM_HEIGHT", "1.0"))
    nx = int(os.environ.get("XFEM_NX", "41"))
    ny = int(os.environ.get("XFEM_NY", "21"))
    crack_length = float(os.environ.get("XFEM_CRACK_LENGTH", "0.20"))
    thickness = float(os.environ.get("XFEM_THICKNESS", "0.01"))
    E = float(os.environ.get("XFEM_E", "2.1e11"))
    nu = float(os.environ.get("XFEM_NU", "0.30"))
    base_uy_top = float(os.environ.get("XFEM_UY_TOP", "5.0e-4"))
    base_uy_bottom = float(os.environ.get("XFEM_UY_BOTTOM", "-5.0e-4"))

    h_char = min(width / max(nx - 1, 1), height / max(ny - 1, 1))
    growth_step = float(os.environ.get("XFEM_GROWTH_DA", str(2.0 * h_char)))
    max_steps = int(os.environ.get("XFEM_GROWTH_STEPS", "8"))
    max_length = float(os.environ.get("XFEM_GROWTH_MAX_A", str(0.85 * width)))
    K_IC = float(os.environ.get("XFEM_KIC", "1.0e8"))
    load_max_steps = int(os.environ.get("XFEM_LOAD_STEPS", "12"))
    load_scale_start = float(os.environ.get("XFEM_LOAD_SCALE_START", "0.25"))
    load_scale_step = float(os.environ.get("XFEM_LOAD_SCALE_STEP", "0.1"))

    records = []
    last_result = None
    growth_events = 0
    load_step_id = 0
    load_scale = load_scale_start

    while growth_events < max_steps and load_step_id < load_max_steps:
        uy_top = base_uy_top * load_scale
        uy_bottom = base_uy_bottom * load_scale
        result = solve_xfem_static_crack(nx, ny, width, height, crack_length, thickness, E, nu, uy_top, uy_bottom)
        last_result = result
        summary = result["summary"]
        print(
            f"Load step {load_step_id}: scale={load_scale:.4e}, a={crack_length:.4e}, "
            f"K_I={summary['K_I']:.4e}, J={summary['J']:.4e}, COD_tip={summary['cod_tip']:.4e}"
        )
        records.append(
            {
                "step": load_step_id,
                "growth_event": growth_events,
                "load_scale": load_scale,
                "crack_length": crack_length,
                "summary": summary,
            }
        )

        if summary["K_I"] >= K_IC:
            next_length = crack_length + growth_step
            if next_length >= max_length:
                print(f"Stopping growth: reached max crack length limit ({max_length:.4e})")
                break
            crack_length = next_length
            growth_events += 1
            print(
                f"Crack advanced after trigger: new a={crack_length:.4e}, "
                f"trigger K_I={summary['K_I']:.4e} >= K_IC={K_IC:.4e}"
            )
        else:
            load_step_id += 1
            load_scale += load_scale_step
            if load_step_id >= load_max_steps:
                print("Stopping growth: exhausted load increments without further crack advance")
                break

    table_path = os.environ.get("XFEM_GROWTH_TABLE", "xfem_growth_history.csv")
    fig_path = os.environ.get("XFEM_GROWTH_FIGURE", "xfem_growth_history.png")
    save_growth_table(records, table_path)
    plot_growth_history(records, fig_path)
    return records, last_result


if __name__ == "__main__":
    if os.environ.get("XFEM_SCAN", "").lower() in {"1", "true", "yes", "on"}:
        run_xfem_convergence_scan()
    elif os.environ.get("XFEM_GROWTH", "").lower() in {"1", "true", "yes", "on"}:
        records, last_result = run_xfem_crack_growth()
        if last_result is not None:
            figure_path = os.environ.get("XFEM_FIGURE", "static_plane_stress_xfem_crack.png")
            state_path = os.environ.get("XFEM_STATE", "static_plane_stress_xfem_crack_state.npz")
            plot_results(
                last_result["nodes"],
                last_result["elements"],
                last_result["u"],
                last_result["von_mises"],
                last_result["cod"],
                last_result["crack_tip"],
                last_result["crack_y"],
                last_result["enrich"],
                figure_path,
            )
            save_state(
                state_path,
                last_result["nodes"],
                last_result["elements"],
                last_result["u"],
                last_result["stresses"],
                last_result["von_mises"],
                last_result["cod"],
                last_result["enrich"],
                last_result["summary"],
            )
    else:
        result = run_xfem_static_crack()
        print_enrichment_details(result["enrich"])
        print_summary(result["summary"])
        figure_path = os.environ.get("XFEM_FIGURE", "static_plane_stress_xfem_crack.png")
        state_path = os.environ.get("XFEM_STATE", "static_plane_stress_xfem_crack_state.npz")
        plot_results(
            result["nodes"],
            result["elements"],
            result["u"],
            result["von_mises"],
            result["cod"],
            result["crack_tip"],
            result["crack_y"],
            result["enrich"],
            figure_path,
        )
        save_state(
            state_path,
            result["nodes"],
            result["elements"],
            result["u"],
            result["stresses"],
            result["von_mises"],
            result["cod"],
            result["enrich"],
            result["summary"],
        )
