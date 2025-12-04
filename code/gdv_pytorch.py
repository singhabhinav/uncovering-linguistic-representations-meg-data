import torch
from numpy import unique, concatenate, zeros
import numpy as np
import matplotlib.pyplot as plt


def plot_clusters(data, labels):
    # Get unique labels
    unique_labels = np.unique(labels)

    # Create a color map
    colors = plt.colormaps['tab10']

    plt.figure(figsize=(8, 6))
    
    # Plot each cluster
    for idx, label in enumerate(unique_labels):
        cluster_data = data[labels == label]
        plt.scatter(cluster_data[:, 0], cluster_data[:, 1], 
                    color=colors(idx), 
                    label=f'Cluster {label}', 
                    alpha=0.6)

    plt.title('Generated Clusters')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    plt.axis('equal')
    plt.grid()
    plt.show()

# ------------------------------------------------------------------------------
def makeGDVData(dta, lab):
    res = []
    labels = unique(lab)
    for L in labels:
        res.append(dta[lab == L])
    return res

# ------------------------------------------------------------------------------
def zScoreSpecial(data):
    # get parameters
    NC = len(data)  # number of clusters
    ND = data[0].shape[1]  # number of dimensions

    # copy data --> zData
    zData = []
    for C in range(NC):
        arr = data[C].clone()  # clone to avoid inplace modification
        zData.append(arr)

    # compute means and STDs for each dimension, over ALL data
    all_data = torch.cat(zData)
    mu = torch.zeros(ND, dtype=torch.float64)
    sig = torch.zeros(ND, dtype=torch.float64)
    
    for D in range(ND):
        mu[D] = all_data[:, D].mean()
        sig[D] = all_data[:, D].std()

    # z-score the data in each cluster
    for C in range(NC):
        for D in range(ND):
            zData[C][:, D] = (zData[C][:, D] - mu[D]) / (2 * sig[D])

    # replace NaN and inf by 0
    for C in range(NC):
        nan_or_inf = torch.isnan(zData[C]) | torch.isinf(zData[C])
        zData[C][nan_or_inf] = 0.0

    return zData

# ------------------------------------------------------------------------------
def computeGDV(data):
    # get parameters
    NC = len(data)  # number of clusters
    ND = data[0].shape[1]  # number of dimensions

    # convert data to float64 for precision
    zData = [cluster.double() for cluster in data]

    # dimension-wise z-scoring
    zData = zScoreSpecial(zData)

    # intra-cluster distances
    dIntra = torch.zeros(NC, dtype=torch.float64)
    for C in range(NC):
        NP = zData[C].shape[0]
        if NP > 1:
            dis = torch.cdist(zData[C], zData[C], p=2)  # pairwise euclidean distance
            dIntra[C] = torch.sum(dis) / (NP * (NP - 1))  # exclude diagonal elements
        else:
            dIntra[C] = 0


    # inter-cluster distances
    dInter = torch.zeros((NC, NC), dtype=torch.float64)
    for C1 in range(NC):
        NP1 = zData[C1].shape[0]
        for C2 in range(NC):
            NP2 = zData[C2].shape[0]
            dis = torch.cdist(zData[C1], zData[C2], p=2)
            if NP1 > 0 and NP2 > 0:
                dInter[C1][C2] = torch.sum(dis) / (NP1 * NP2)  # mean pairwise distance between clusters
            else:
                dInter[C1][C2] = 0 


    # compute GDV
    pre = 1.0 / torch.sqrt(torch.tensor(float(ND), dtype=torch.float64))
    intraMean = dIntra.mean()
    interMean = torch.sum(torch.triu(dInter, diagonal=1)) / (NC * (NC - 1) / 2)

    gdv = pre * (intraMean - interMean)
    if torch.isnan(gdv) or torch.isinf(gdv):
        gdv = torch.tensor(1e-5)

    print(f'Intra Mean: {pre * intraMean}, Inter Mean: {pre * interMean}, GDV: {gdv}')

    return pre * intraMean, pre * interMean, gdv

# ------------------------------------------------------------------------------
def cmpGDV(dta, lab):
    gdvData = makeGDVData(dta, lab)
    intraMean, interMean, gdv = computeGDV(gdvData)
    return intraMean, interMean, gdv

# ------------------------------------------------------------------------------
def TestGDV():
    # TEST 1

    # generate first cluster
    mean = np.array([0.0, 0.0])
    cov = np.array([[0.04, 0.0], [0.0, 0.04]])
    np.random.seed(978820)
    cluster1 = np.random.multivariate_normal(mean, cov, 1000)

    # generate second cluster
    mean = np.array([1.0, 1.0])
    cov = np.array([[0.04, 0.0], [0.0, 0.04]])
    np.random.seed(978820)
    cluster2 = np.random.multivariate_normal(mean, cov, 1000)

    # concatenate clusters into one dataset and corresponding labels
    data = np.vstack([cluster1, cluster2])
    labels = np.array([0] * 1000 + [1] * 1000)
    plot_clusters(data, labels)

    # convert data to torch tensors
    data_tensor = torch.tensor(data, dtype=torch.float64)
    labels_tensor = torch.tensor(labels)

    # compute GDV
    intraMean, interMean, gdv = cmpGDV(data_tensor, labels_tensor)
    print('GDV = ', gdv)

    # TEST 2
    # generate first cluster
    mean = np.array([0.0, 0.0])
    cov = np.array([[1.0, 0.0], [0.0, 1.0]])
    np.random.seed(978820)
    cluster1 = np.random.multivariate_normal(mean, cov, 1000)

    # generate second cluster
    mean = np.array([1.0, 1.0])
    cov = np.array([[1.0, 0.0], [0.0, 1.0]])
    np.random.seed(978820)
    cluster2 = np.random.multivariate_normal(mean, cov, 1000)

    # concatenate clusters into one dataset and corresponding labels
    data = np.vstack([cluster1, cluster2])
    labels = np.array([0] * 1000 + [1] * 1000)
    plot_clusters(data, labels)

    # convert data to torch tensors
    data_tensor = torch.tensor(data, dtype=torch.float64)
    labels_tensor = torch.tensor(labels)

    # compute GDV
    intraMean, interMean, gdv = cmpGDV(data_tensor, labels_tensor)
    print('GDV = ', gdv)


TestGDV()
