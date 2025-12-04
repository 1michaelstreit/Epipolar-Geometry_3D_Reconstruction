import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sparse
from scipy.sparse.linalg import lsmr

def get_normalization_matrix(x):
    """
    get_normalization_matrix Returns the transformation matrix used to normalize
    the inputs x
    Normalization corresponds to subtracting mean-position and positions
    have a mean distance of sqrt(2) to the center
    """
    # Input: x 3*N
    #
    # Output: T 3x3 transformation matrix of points

    # TO DO TASK:
    # --------------------------------------------------------------
    # Estimate transformation matrix used to normalize
    # the inputs x
    # --------------------------------------------------------------

    # Get centroid and mean-distance to centroid
    centroid = np.mean(x[:2, :], axis=1) 
    x_centered = x[:2, :] - centroid[:, np.newaxis] # move all pixel to the center
    scale = np.sqrt(2) / np.mean(np.linalg.norm(x_centered, axis=0))    # scalefactor that avg. distance of points from the origin is sqrt(2)
    T = np.array([[scale, 0, -scale*centroid[0]],
                    [0, scale, -scale*centroid[1]],
                    [0, 0, 1]])

    return T

def eight_points_algorithm(x1, x2, normalize=True):
    """
    Calculates the fundamental matrix between two views using the normalized 8 point algorithm
    Inputs:
                    x1      3xN     homogeneous coordinates of matched points in view 1
                    x2      3xN     homogeneous coordinates of matched points in view 2
    Outputs:
                    F       3x3     fundamental matrix
    """
    N = x1.shape[1]

    if normalize:
        # Construct transformation matrices to normalize the coordinates
        T1 = get_normalization_matrix(x1)
        T2 = get_normalization_matrix(x2)

        # Normalize inputs
        x1_norm = T1 @ x1  # apply T to all points
        x2_norm = T2 @ x2  # apply T to all points


    else:
        x1_norm = x1
        x2_norm = x2

    # Construct matrix A encoding the constraints on x1 and x2
    A = np.zeros((N, 9))
    for i in range(N):
        u1, v1 = x1_norm[0, i], x1_norm[1, i]
        u2, v2 = x2_norm[0, i], x2_norm[1, i]
        A[i] = [u2*u1, u2*v1, u2, v2*u1, v2*v1, v2, u1, v1, 1]


    # Solve for f using SVD
    _, _, Vt = np.linalg.svd(A)
    f = Vt[-1]  # last row of V^T corresponds to smallest singular value
    F = f.reshape(3, 3)

    # Enforce that rank(F)=2
    U, S, Vt = np.linalg.svd(F)
    S[2] = 0  # set smallest singular value to zero
    F = U @ np.diag(S) @ Vt

    if normalize:
        # Transform F back
        F = T2.T @ F @ T1

    return F


def right_epipole(F):
    """
    Computes the (right) epipole from a fundamental matrix F.
    (Use with F.T for left epipole.)
    """

    # The epipole is the null space of F (F * e = 0)
    _, _, Vt = np.linalg.svd(F)
    e = Vt[-1]            # last row of Vt is the right null vector
    e = e / e[2]          # normalize homogeneous coordinate
    
    return e


def plot_epipolar_line(im, F, x, e, ax = None):
    """
    Plot the epipole and epipolar line F*x=0 in an image. F is the fundamental matrix
    and x a point in the other image.
    """
    m, n = im.shape[:2]  # image size

    # Compute epipolar line l = F*x
    l = F @ x
    a, b, c = l

    points = []

    # Check intersections with image borders
    if b != 0:
        y_left = -c / b
        y_right = -(a*(n-1) + c)/b
        if 0 <= y_left < m:
            points.append((0, y_left))
        if 0 <= y_right < m:
            points.append((n-1, y_right))
    if a != 0:
        x_top = -c / a
        x_bottom = -(b*(m-1) + c)/a
        if 0 <= x_top < n:
            points.append((x_top, 0))
        if 0 <= x_bottom < n:
            points.append((x_bottom, m-1))

    # Need at least two points to plot the line
    if len(points) < 2:
        return

    if ax is None:
        ax = plt.gca()

    # Plot epipolar line
    ax.plot([points[0][0], points[1][0]], [points[0][1], points[1][1]], linewidth=2)

    # Plot epipole if inside image
    epipole_x = e[0] / e[2]
    epipole_y = e[1] / e[2]
    if 0 <= epipole_x < n and 0 <= epipole_y < m:
        ax.plot(epipole_x, epipole_y, 'ro', markersize=6)

    # Set axis limits
    ax.set_xlim(0, n)
    ax.set_ylim(m, 0)  # flip y-axis for image coordinates
    ax.axis('off')


def ransac(x1, x2, threshold, num_steps=1000, random_seed=42):
    if random_seed is not None:
        np.random.seed(random_seed)  # we are using a random seed to make the results reproducible
    # setup variables

    N = x1.shape[1]
    best_F = None
    best_inliers = None
    max_inliers = 0

    for _ in range(num_steps):

        # Sample 8 random correspondences
        idx = np.random.choice(N, 8, replace=False)
        x1_sample = x1[:, idx]
        x2_sample = x2[:, idx]

        # Compute candidate F using 8-point algo
        F_candidate = eight_points_algorithm(x1_sample, x2_sample, normalize=True)

        # Compute symmetric epipolar distance
        l2 = (F_candidate @ x1)     # epipolar lines in image 2

        # error = |x2^T * F * x1|
        errors = np.abs(np.sum(x2 * l2, axis=0)) # epipolar constraint error

        # Determine inliers
        inliers = errors < threshold
        count = inliers.sum()

        if count > max_inliers:
            max_inliers = count
            best_F = F_candidate
            best_inliers = inliers.copy()

    # Re-estimate F with all the inliers
    F = eight_points_algorithm(x1[:, best_inliers], x2[:, best_inliers], normalize=True)

    # find final inliers with F
    errors = np.abs(np.sum(x2 * (F @ x1), axis=0))
    inliers = errors < threshold

    return F, inliers  # F is estimated fundamental matrix and inliers is an indicator (boolean) numpy array


def decompose_essential_matrix(E, x1, x2):
    """
    Decomposes E into a rotation and translation matrix using the
    normalized corresponding points x1 and x2.
    """

    # Fix left camera-matrix
    Rl = np.eye(3)
    tl = np.array([[0, 0, 0]]).T
    Pl = np.concatenate((Rl, tl), axis=1)

    # Compute possible rotations and translations

    # SVD of E, extracxt rotation and translation
    U, S, Vt = np.linalg.svd(E)

    # Ensure proper rotation (det(R)=+1)
    if np.linalg.det(U) < 0:
        U *= -1
    if np.linalg.det(Vt) < 0:
        Vt *= -1

    # Two possible rotations
    W = np.array([[0, -1, 0],       # W = fixed 90° rotation matrix
                  [1,  0, 0],
                  [0,  0, 1]])

    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt

    # Make sure rotations are proper (det=1)
    if np.linalg.det(R1) < 0:
        R1 *= -1
    if np.linalg.det(R2) < 0:
        R2 *= -1

    # Two possible translations
    t = U[:, 2:3]
    t1 = t   # translation = third column of U
    t2 = -t1


    # Four possibilities
    Pr = [np.concatenate((R1, t1), axis=1),
          np.concatenate((R1, t2), axis=1),
          np.concatenate((R2, t1), axis=1),
          np.concatenate((R2, t2), axis=1)]

    # Compute reconstructions for all possible right camera-matrices
    X3Ds = [infer_3d(x1[:, 0:1], x2[:, 0:1], Pl, x) for x in Pr]

    # Compute projections on image-planes and find when both cameras see point
    test = [np.prod(np.hstack((Pl @ np.vstack((X3Ds[i], [[1]])), Pr[i] @ np.vstack((X3Ds[i], [[1]])))) > 0, 1) for i in
            range(4)]
    test = np.array(test)
    idx = np.where(np.hstack((test[0, 2], test[1, 2], test[2, 2], test[3, 2])) > 0.)[0][0]

    # Choose correct matrix
    Pr = Pr[idx]

    return Pl, Pr


def infer_3d(x1, x2, Pl, Pr):
    # INFER3D Infers 3d-positions of the point-correspondences x1 and x2, using
    # the rotation matrices Rl, Rr and translation vectors tl, tr. Using a
    # least-squares approach.

    M = x1.shape[1]
    # Extract rotation and translation
    Rl = Pl[:3, :3]
    tl = Pl[:3, 3]
    Rr = Pr[:3, :3]
    tr = Pr[:3, 3]

    # Construct matrix A with constraints on 3d points
    row_idx = np.tile(np.arange(4 * M), (3, 1)).T.reshape(-1)
    col_idx = np.tile(np.arange(3 * M), (1, 4)).reshape(-1)

    A = np.zeros((4 * M, 3))
    A[:M, :3] = x1[0:1, :].T @ Rl[2:3, :] - np.tile(Rl[0:1, :], (M, 1))
    A[M:2 * M, :3] = x1[1:2, :].T @ Rl[2:3, :] - np.tile(Rl[1:2, :], (M, 1))
    A[2 * M:3 * M, :3] = x2[0:1, :].T @ Rr[2:3, :] - np.tile(Rr[0:1, :], (M, 1))
    A[3 * M:4 * M, :3] = x2[1:2, :].T @ Rr[2:3, :] - np.tile(Rr[1:2, :], (M, 1))

    A = sparse.csr_matrix((A.reshape(-1), (row_idx, col_idx)), shape=(4 * M, 3 * M))

    # Construct vector b
    b = np.zeros((4 * M, 1))
    b[:M] = np.tile(tl[0], (M, 1)) - x1[0:1, :].T * tl[2]
    b[M:2 * M] = np.tile(tl[1], (M, 1)) - x1[1:2, :].T * tl[2]
    b[2 * M:3 * M] = np.tile(tr[0], (M, 1)) - x2[0:1, :].T * tr[2]
    b[3 * M:4 * M] = np.tile(tr[1], (M, 1)) - x2[1:2, :].T * tr[2]

    # Solve for 3d-positions in a least-squares way
    w = lsmr(A, b)[0]
    x3d = w.reshape(M, 3).T

    return x3d
