function [TSQAval, RLV, SR, info] =TSQA_cal(I0, I, p)
% EVALUATE_TSQA End-to-end Texture-Structure Quality Assessment.
%   [TSQAval, RLV, SR, info] = evaluate_TSQA(I0, I, p)
%   Inputs:
%     I0 - Original (reference) RGB/gray image or file path
%     I  - Texture-filtered RGB/gray image or file path
%     p  - Optional parameter struct (see TSQA_defaults)

if nargin < 3 || isempty(p), p = struct(); end
p = TSQA_defaults(p);

% Stage 1: Adaptive Texture-Structure Region Identification
[L, regionInfo] = AutoTexseg_Kopt(I0, p.regionParams);

% Stage 2: Texture-Structure Decoupled Sampling
[D, MT, MS] = TSQA_sampling(I0, I, L, p);

% Stage 3 & 4: Quality Measurement & Complementarity-Aware Aggregation
[TSQAval, RLV, SR, info] = TSQA(D);
info.regionInfo = regionInfo;
info.MT = MT;
info.MS = MS;
end

%% ========================================================================
%  Configuration & Input Validation
%  ========================================================================

function p = TSQA_defaults(p)
if nargin == 0 || isempty(p), p = struct(); end
D = struct( ...
    'rT', 5, 'rS', 15, 'NS', 20, ...
    'sigmaD', 2, 'gradientPercentile', 85, 'screenZ', 1.96, ...
    'scales', [0.5 1 2 4], 'weights', [], 'epsilonE', 1e-10, ...
    'rlvMode', 'variance', ...          % 'variance' (paper) | 'rms' | 'joint'
    'textureSmoothSigma', 0.4, 'textureLambda', 0.6, 'textureMinFeature', 1e-6, ...
    'srMode', 'tolerance', ...          % 'tolerance' (paper) | 'guided' | 'soft' | 'jaccard'
    'delta', 2, 'sigmaTheta', pi/6, 'cannySigma', 1, ...
    'srFreeShift', 1, 'srDistanceScale', 2, 'srMaxShift', 5, ...
    'structureEdgeMode', 'auto', 'structureSmoothSigma', 3, 'minEdgePixels', 1, ...
    'alpha', 0.5, 'kappa', 6, 'c', 0.5, ...
    'draw', false, ...
    'regionParams', struct('draw', false));

f = fieldnames(D);
for i = 1:numel(f)
    if ~isfield(p, f{i}), p.(f{i}) = D.(f{i}); end
end
if isempty(p.weights), p.weights = ones(size(p.scales)); end
assert(numel(p.weights) == numel(p.scales) && all(p.scales > 0) && all(p.weights > 0));
p.scales  = p.scales(:).';
p.weights = p.weights(:).' / sum(p.weights);

assert(p.rT >= 1 && p.rS > p.rT && mod(p.rT,1) == 0 && mod(p.rS,1) == 0);
assert(p.NS >= 1 && mod(p.NS,1) == 0 && p.delta > 0 && p.sigmaTheta > 0);
assert(p.epsilonE > 0 && p.sigmaD > 0 && p.cannySigma > 0);
assert(p.alpha >= 0 && p.alpha <= 1 && p.kappa > 0);
assert(p.gradientPercentile >= 0 && p.gradientPercentile <= 100 && p.screenZ >= 0);
end

function I = TSQA_rgb(I)
if ischar(I) || isstring(I), I = imread(I); end
I = im2double(I);
if ismatrix(I), I = repmat(I, 1, 1, 3); end
assert(ndims(I) == 3 && size(I,3) == 3 && all(isfinite(I(:))) && all(I(:) >= 0) && all(I(:) <= 1), ...
    'Use finite RGB/gray images in [0,1].');
end

%% ========================================================================
%  Stage 1: Adaptive Texture-Structure Region Identification
%  ========================================================================

function [L, info] = AutoTexseg_Kopt(I0, p)
if nargin < 2 || isempty(p), p = struct(); end
D = struct('sigma', 3, 'edgeThreshold', 0.012, 'edgeDensityMax', 0.065, ...
    'boundaryDensityMax', 0.035, 'draw', false, ...
    'thinDensityMax', 0.015, 'thinBoundaryMax', 0.008, ...
    'minContourLength', 12, 'barrierRadius', 2, 'seedSupportMin', 0.15, ...
    'expandTexture', true, 'allowRelativeFallback', true, ...
    'relativeSlack', 0.15, 'manualCluster', [], ...
    'beta', 0.01, 'maxSilhouetteSamples', 800, 'seed', 50);
f = fieldnames(D);
for j = 1:numel(f), if ~isfield(p, f{j}), p.(f{j}) = D.(f{j}); end, end

if ischar(I0) || isstring(I0), I0 = imread(I0); end
if ismatrix(I0), I0 = repmat(I0, 1, 1, 3); end
[m, n, ~] = size(I0);
assert(size(I0,3) == 3, 'Expected RGB or grayscale.');

t = tic;
[A, pixelIdxList, N] = image_superpixel(I0);

% Proposition 1 & 2: Low-rank spectral guidance + penalized silhouette K*
[kN, idx, specInfo] = selectOptimalClusters(A, p.beta, p.maxSilhouetteSamples, p.seed);

C = zeros(m, n);
for i = 1:N, C(pixelIdxList{i}) = idx(i); end
area = accumarray(C(:), 1, [kN 1]);
[~, order] = sort(area, 'descend');

X = im2double(I0);
G = zeros(m, n);
for k = 1:3
    J = imgaussfilt(X(:,:,k), p.sigma, 'Padding', 'replicate');
    [gx, gy] = gradient(J);
    G = G + gx.^2 + gy.^2;
end
G = sqrt(G / 3);
E = G >= p.edgeThreshold;
Ethin = bwareaopen(bwmorph(E, 'thin', Inf), p.minContourLength, 8);

L = false(m, n); selected = NaN;
interior = nan(kN,1); boundary = interior; thinDensity = interior; thinBoundary = interior;
accepted = false(kN,1);

for j = 1:kN
    k = order(j); M = (C == k);
    B = M & imdilate(~M, strel('disk', 2, 0));
    interior(j)     = nnz(E & M) / max(1, area(k));
    boundary(j)     = nnz(E & B) / max(1, area(k));
    thinDensity(j)  = nnz(Ethin & M) / max(1, area(k));
    thinBoundary(j) = nnz(Ethin & B) / max(1, area(k));
    accepted(j)     = area(k) > 0 && interior(j) <= p.edgeDensityMax && boundary(j) <= p.boundaryDensityMax;
    if isnan(selected) && accepted(j), selected = k; L = M; end
end

assert(p.edgeDensityMax > 0 && p.boundaryDensityMax > 0 && p.relativeSlack >= 0);
burden = max(interior / p.edgeDensityMax, boundary / p.boundaryDensityMax);
burden(area(order) == 0) = Inf;
relativeAccepted = false(kN, 1);
selectionMode = 'strict';

if ~isempty(p.manualCluster)
    assert(isscalar(p.manualCluster) && any(C(:) == p.manualCluster), 'manualCluster invalid.');
    selected = p.manualCluster; L = (C == selected); selectionMode = 'manual';
elseif isnan(selected) && p.allowRelativeFallback
    best = min(burden);
    relativeAccepted = isfinite(burden) & burden <= best * (1 + p.relativeSlack) + eps;
    j = find(relativeAccepted, 1, 'first');
    if ~isempty(j)
        selected = order(j); L = (C == selected); selectionMode = 'relative';
        warning('AutoTexseg:RelativeFallback', 'Provisional cluster %d selected.', selected);
    end
end
if isnan(selected), selectionMode = 'none'; end

seed = logical(L);
barrier = E | imclose(E, strel('disk', p.barrierRadius, 0));
if p.expandTexture && any(seed(:)) && strcmp(selectionMode, 'strict')
    CC = bwconncomp(~barrier, 4);
    L = seed & ~barrier;
    for j = 1:CC.NumObjects
        ix = CC.PixelIdxList{j};
        if nnz(seed(ix)) / numel(ix) >= p.seedSupportMin, L(ix) = true; end
    end
    if ~any(L(:))
        L = seed;
        warning('AutoTexseg:NoSafeExpansion', 'Retaining original candidate mask.');
    end
end

L = double(L);
info = struct('seedMask', seed, 'expansionAdded', logical(L) & ~seed, ...
    'structureBarrier', barrier, 'thinEdges', Ethin, ...
    'seedCoverage', mean(seed(:)), 'finalCoverage', mean(L(:)), ...
    'clusterMap', C, 'structureMap', G, 'strongEdges', E, ...
    'selectedCluster', selected, 'found', ~isnan(selected) && any(L(:)), ...
    'selectedRank', find(order == selected, 1), 'selectedStructure', E & logical(L), ...
    'selectionMode', selectionMode, 'strictPassed', any(accepted), ...
    'provisional', strcmp(selectionMode, 'relative'), 'K', kN, ...
    'spectralInfo', specInfo, 'regionTime', toc(t), 'ML', logical(L), 'params', p, ...
    'textureImage', bsxfun(@times, X, L), 'nonTextureImage', bsxfun(@times, X, 1 - L));
info.regionTable = table((1:kN)', order, area(order), area(order)/numel(C), ...
    interior, boundary, thinDensity, thinBoundary, accepted, burden, relativeAccepted, order == selected, ...
    'VariableNames', {'Rank','Cluster','Area','Coverage','StructureDensity','BoundaryDensity', ...
    'ThinDensity','ThinBoundary','Accepted','StructuralBurden','RelativeAccepted','Selected'});
if isnan(selected), warning('AutoTexseg:NoCandidate', 'Returning empty texture mask.'); end
end

function [Kopt, idxFull, specInfo] = selectOptimalClusters(A, beta, maxSamples, seed)
% Proposition 1 (Low-rank QR spectrum) + Proposition 2 (Sufficient-statistic silhouette)
A = double(A);
[N, d] = size(A);
norms = sqrt(sum(A.^2, 2));
nz = norms > 0;
Nnz = nnz(nz);

if Nnz == 0
    Kopt = 1; idxFull = ones(N, 1);
    specInfo = struct('K0', 1, 'Kup', 1, 'degenerate', true);
    return;
end

Y = A(nz, :) ./ norms(nz);

% --- Proposition 1: Low-rank spectral equivalence via QR ---
B = [ones(Nnz, 1), Y];
q = min(Nnz, d + 1);
[~, R] = qr(B, 0);
Jd = diag([1; -ones(d, 1)]);
Hd = R * Jd * R';
Hd = 0.5 * (Hd + Hd');
eigHd = eig(Hd);
lambda = [eigHd; zeros(max(0, Nnz - q), 1)];
deltaLambda = max(lambda) - min(lambda);

isDegenerate = deltaLambda <= 1e-10 * max(1, Nnz);
if isDegenerate
    K0 = 1;
else
    qi = round(10 * (lambda - min(lambda)) / deltaLambda);
    K0 = numel(unique(qi));
end

Nu = size(unique(round(Y, 12), 'rows'), 1);
if isDegenerate || Nnz < 3 || Nu < 2
    Kopt = 1; idxFull = ones(N, 1);
    specInfo = struct('K0', K0, 'Kup', 1, 'degenerate', isDegenerate);
    return;
end

Kup = min([Nnz - 1, Nu, 10, max(6, K0 + 2)]);
if Kup < 2
    Kopt = 1; idxFull = ones(N, 1);
    specInfo = struct('K0', K0, 'Kup', 1, 'degenerate', isDegenerate);
    return;
end

% --- Proposition 2: Penalized cosine silhouette over fixed subset U ---
state = rng; cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
rng(seed);
m = min(Nnz, maxSamples);
U = randperm(Nnz, m);
Yq = Y(U, :);

Kcand = 2:Kup;
bestScore = -Inf;
Kopt = 1;
bestIdxNz = ones(Nnz, 1);

for K = Kcand
    rng(seed);
    idxK = kmeans(Y, K, 'Start', 'plus', 'Distance', 'cosine', 'Replicates', 1);

    nk = accumarray(idxK, 1, [K 1]);
    if any(nk == 0), continue; end  % exclude invalid partitions

    % Accumulate cluster sums T in O(Nd)
    T = zeros(K, d);
    for l = 1:K
        T(l, :) = sum(Y(idxK == l, :), 1);
    end

    % Mean dissimilarities from queries U to all clusters in O(mKd)
    M = 1 - (Yq * T') ./ nk';
    idxq = idxK(U);

    a = zeros(m, 1);
    b = zeros(m, 1);
    s = zeros(m, 1);

    for i = 1:m
        c = idxq(i);
        nc = nk(c);
        if nc <= 1
            s(i) = 0;
            continue;
        end
        a(i) = (nc / (nc - 1)) * M(i, c);
        row = M(i, :);
        row(c) = Inf;
        b(i) = min(row);
        denom = max([a(i), b(i), 1e-12]);
        s(i) = (b(i) - a(i)) / denom;
    end

    Shat = mean(s);
    score = Shat - beta * (K - 2);
    if score > bestScore  % strict > breaks ties in favor of smaller K
        bestScore = score;
        Kopt = K;
        bestIdxNz = idxK;
    end
end

idxFull = ones(N, 1);
idxFull(nz) = bestIdxNz;
specInfo = struct('K0', K0, 'Kup', Kup, 'Kopt', Kopt, 'bestScore', bestScore, 'degenerate', false);
end

function [A, pixelIdxList, N] = image_superpixel(I0)
[m, n, ~] = size(I0);
gausFilter = fspecial('gaussian', [5 5], 2);
I = imfilter(I0, gausFilter, 'replicate');
Alab = single(rgb2lab(I));
DI   = single(calDI(I));
Lbp  = single(computeLBP(Alab(:,:,1))); % Lightness channel C_L
p    = 17; if min([m, n]) > 400, p = 11; end

[LL, N] = superpixels(Alab + 1.5 * DI, max(1, round(m * n / p / p)), 'isInputLab', true);
pixelIdxList = label2idx(LL);

A = zeros(N, 4, 'single');
for i = 1:N
    ix = pixelIdxList{i};
    A(i,1) = mean(Alab(ix));
    A(i,2) = mean(Alab(ix + m*n));
    A(i,3) = mean(Alab(ix + 2*m*n));
    A(i,4) = mean(Lbp(ix));
end
end

function DI = calDI(I)
if ~isa(I, 'double'), I = double(I) / 255; end
[~, ~, nchannel] = size(I);
if nchannel == 1
    DI = im2uint8(calDF(I));
else
    DI = zeros(size(I), 'uint8');
    for k = 1:3, DI(:,:,k) = im2uint8(calDF(I(:,:,k))); end
end
end

function DF = calDF(im)
proci = padarray(im, [1 1], 'replicate');
[row, clm] = size(proci);
Dx = (proci(2:row-1, 3:clm) - proci(2:row-1, 1:clm-2)) / 2;
Dy = (proci(3:row, 2:clm-1) - proci(1:row-2, 2:clm-1)) / 2;
DF = hypot(Dx, Dy);
end

function lbp = computeLBP(image)
[rows, cols] = size(image);
lbp = zeros(rows, cols);
offsets = [-1 -1; -1 0; -1 1; 0 1; 1 1; 1 0; 1 -1; 0 -1];
for i = 2:rows-1
    for j = 2:cols-1
        center = double(image(i, j));
        val = 0;
        for k = 1:8
            if double(image(i + offsets(k,1), j + offsets(k,2))) >= center
                val = val + 2^(k - 1);
            end
        end
        lbp(i, j) = val;
    end
end
end

%% ========================================================================
%  Stage 2: Texture-Structure Decoupled Sampling
%  ========================================================================

function [D, MT, MS] = TSQA_sampling(I0, I, L, p)
if nargin < 4 || isempty(p), p = struct(); end
p = TSQA_defaults(p);
X = TSQA_rgb(I0); J = TSQA_rgb(I);
assert(isequal(size(X), size(J)), 'Images must be registered and same size.');
[H, W, ~] = size(X);
assert(isequal(size(L), [H W]) && all(L(:) == 0 | L(:) == 1), 'Invalid binary mask.');

L = logical(L); g0 = rgb2gray(X); g = rgb2gray(J);
t = tic;
[MT, MS, T, S, selection] = selectPatches(g0, L, p);
assert(~any(MT(:) & ~L(:)) && ~any(MS(:) & L(:)) && ~any(MT(:) & MS(:)));

F = textureFeatures(g0, g, T, p);

% 对滤波图施加与参考图完全相同的预处理（不预先置零掩膜）
if p.structureSmoothSigma > 0
    J1 = imgaussfilt(g, p.structureSmoothSigma, ...
        'FilterSize', 2*ceil(2*p.structureSmoothSigma)+1, 'Padding', 'replicate');
else
    J1 = g;
end

if strcmp(selection.edgeMode, 'original')
    E = multiAbstract1(im2uint8(J1)) ~= 0;
else
    E = edge(J1, 'Canny', selection.threshold, p.cannySigma);
end
assert(isequal(size(E), [H W]), 'Invalid edge map.');

% 仅在结构支撑 MS (= patchMask & ~L) 内提取边缘与梯度，避免掩膜边界伪边缘
A = TSQA_edges(selection.structureImage, selection.edgeMap, MS);
B = TSQA_edges(J1, E, MS);

D = struct('ML', L, 'MT', MT, 'MS', MS, 'texturePatches', T, 'structurePatches', S, ...
    'structureSelection', selection, 'structureGridMask', MS, ...
    'textureCount', size(T,1), 'structureCount', size(S,1), ...
    'originalImage', X, 'filteredImage', J, 'g0', g0, 'g', g, 'textureFeatures', F, ...
    'referenceEdgeData', A, 'filteredEdgeData', B, 'filteredStructure', J1, ...
    'filteredEdgeMap', E, 'params', p, 'samplingTime', toc(t));
end

function [MT, MS, T, S, selection] = selectPatches(g, ML, p)
[H, W] = size(g);
G = imgradient(g, 'sobel');
D = abs(g - imgaussfilt(g, p.sigmaD, 'Padding', 'replicate'));

T = gridpatch(ML, p.rT);
z = zeros(size(T,1), 3);
th = prctile(G(:), p.gradientPercentile);
for i = 1:size(T,1)
    ix = indices(T(i,:), H, W);
    v = D(ix);
    z(i,:) = [mean(v), std(v), mean(G(ix))];
end
ok = z(:,3) <= th;
T = T(ok,:); z = z(ok,:);
if size(T,1) > 1
    ok = all(abs(z - mean(z,1)) <= p.screenZ * std(z,0,1) + 1e-12, 2);
    T = T(ok,:);
end

M = ~ML; w = 2 * p.rS + 1;
if p.structureSmoothSigma > 0
    J = imgaussfilt(g, p.structureSmoothSigma, ...
        'FilterSize', 2*ceil(2*p.structureSmoothSigma)+1, 'Padding', 'replicate');
else
    J = g;
end

% 在全图提取边缘（不乘 M，避免人为制造边界阶跃）
mode = lower(char(p.structureEdgeMode));
if strcmp(mode, 'auto')
    if exist('multiAbstract1', 'file') ~= 0, mode = 'original'; else, mode = 'canny'; end
end
if strcmp(mode, 'original')
    E = multiAbstract1(im2uint8(J)) ~= 0; threshold = [];
elseif strcmp(mode, 'canny')
    [E, threshold] = edge(J, 'Canny', [], p.cannySigma);
else
    error('structureEdgeMode must be auto, canny or original.');
end

% 仅统计候选结构区 M 内的有效边缘来筛选高显著性网格
EM = E & M;
[x, y] = meshgrid(1:w:W-w+1, 1:w:H-w+1);
B = [y(:), x(:), repmat(w, numel(y), 1)];
counts = zeros(size(B,1), 1);
for i = 1:size(B,1), counts(i) = nnz(EM(indices(B(i,:), H, W))); end

eligible = find(counts >= max(1, p.minEdgePixels));
[~, order] = sortrows([-counts(eligible), eligible], [1 2]);
ranked = eligible(order);
chosen = ranked(1:min(p.NS, numel(ranked)));
S = B(chosen, :);

patchMask = false(H, W);
for i = 1:size(S,1), patchMask(indices(S(i,:), H, W)) = true; end

MT = false(H, W);
for i = 1:size(T,1), MT(indices(T(i,:), H, W)) = true; end
MS = patchMask & M;

selection = struct('edgeMode', mode, 'edgeMap', E, 'structureImage', J, ...
    'threshold', threshold, 'patchMask', patchMask, 'candidateCount', numel(eligible), ...
    'edgeCounts', counts(chosen), 'rankedIndices', ranked, 'allPatches', B, ...
    'allScores', counts, 'selectedIndices', chosen);
end


function B = gridpatch(M, r)
[H, W] = size(M); w = 2 * r + 1;
B = zeros(floor(H/w) * floor(W/w), 3); n = 0;
for y = 1:w:H-w+1
    for x = 1:w:W-w+1
        v = M(y:y+w-1, x:x+w-1);
        if all(v(:)), n = n + 1; B(n,:) = [y x w]; end
    end
end
B = B(1:n, :);
end

function ix = indices(b, H, W)
[y, x] = ndgrid(b(1):b(1)+b(3)-1, b(2):b(2)+b(3)-1);
ix = sub2ind([H W], y(:), x(:));
end

function F = textureFeatures(g0, g, T, p)
if p.textureSmoothSigma > 0
    J0 = imgaussfilt(g0, p.textureSmoothSigma, 'FilterSize', 2*ceil(2*p.textureSmoothSigma)+1, 'Padding', 'replicate');
else
    J0 = g0;
end
if ~strcmpi(p.rlvMode, 'joint')
    F = struct('A', TSQA_energy(g0, T, p), 'B', TSQA_energy(g, T, p), 'originalTexture', g0, 'filteredTexture', g);
    return;
end
G0 = imgradient(J0, 'sobel'); G1 = imgradient(g, 'sobel');
N = size(T,1); A = zeros(N,2); B = A;
for i = 1:N
    r = T(i,1):T(i,1)+T(i,3)-1; c = T(i,2):T(i,2)+T(i,3)-1;
    a = J0(r,c); b = g(r,c); x = G0(r,c); y = G1(r,c);
    A(i,:) = [std(a(:),1), mean(x(:))];
    B(i,:) = [std(b(:),1), mean(y(:))];
end
F = struct('A', A, 'B', B, 'originalTexture', J0, 'filteredTexture', g);
end

function E = TSQA_energy(g, T, p)
E = zeros(size(T,1), numel(p.scales));
for s = 1:numel(p.scales)
    sig = p.scales(s);
    L = sig^2 * imfilter(imgaussfilt(g, sig, 'Padding', 'replicate'), [0 1 0; 1 -4 1; 0 1 0], 'replicate');
    for i = 1:size(T,1)
        b = T(i,:);
        v = L(b(1):b(1)+b(3)-1, b(2):b(2)+b(3)-1);
        E(i,s) = var(v(:), 1);
    end
end
end

function E = TSQA_edges(g, B, patchMask)
[gx, gy] = imgradientxy(g, 'sobel');
E = struct('mask', B & patchMask, 'mag', hypot(gx, gy), 'theta', atan2(gy, gx));
end

%% ========================================================================
%  Stage 3 & 4: Quality Measurement & Aggregation
%  ========================================================================

function [TSQAval, RLV, SR, info] = TSQA(D)
p = D.params;
t = tic; [RLV, rlv] = Texpatch(D.textureFeatures, p); tRLV = toc(t);
t = tic; [SR, sr, E0, E] = Strupatch(D, p); tSR = toc(t);

t = tic;
u = RLV; v = SR; f = NaN; status = 'unavailable';
if isfinite(u) && isfinite(v)
    h = 0; if u + v > 0, h = 2 * u * v / (u + v); end
    f = (1 - p.alpha) * (u + v + u * v) / 3 + p.alpha * h;
    status = 'dual';
elseif isfinite(u)
    f = u; status = 'texture-only';
elseif isfinite(v)
    f = v; status = 'structure-only';
end

if RLV == 0 || SR == 0
    TSQAval = 0;
    status = 'zero-constraint';
elseif isfinite(f)
    TSQAval = 1 / (1 + exp(-p.kappa * (f - p.c)));
else
    TSQAval = NaN;
end
tFusion = toc(t);

info = struct('ML', D.ML, 'MT', D.MT, 'MS', D.MS, ...
    'texturePatches', D.texturePatches, 'structurePatches', D.structurePatches, ...
    'RLV', rlv, 'SR', sr, 'referenceEdges', E0.mask, 'filteredEdges', E.mask, ...
    'structureGridMask', D.structureGridMask, 'raw', f, 'status', status, 'params', p, ...
    'time', [tRLV tSR tFusion], 'totalTime', tRLV + tSR + tFusion);
if p.draw
    fprintf('RLV = %.4f\nSR = %.4f\nTSQA = %.4f\n', RLV, SR, TSQAval);
end
end

function [u, detail] = Texpatch(F, p)
A = F.A; B = F.B; N = size(A,1);
if ~strcmpi(p.rlvMode, 'joint')
    [u, detail] = TSQA_RLV(A, B, p); return;
end
valid = A > p.textureMinFeature;
U = nan(N, 2);
U(valid) = max(0, min(1, 1 - B(valid) ./ A(valid)));
w = [p.textureLambda, 1 - p.textureLambda];
V = U; V(~valid) = 0;
den = double(valid) * w';
scores = nan(N, 1); ok = den > 0;
scores(ok) = (V(ok,:) * w') ./ den(ok);
u = NaN; if any(ok), u = mean(scores(ok)); end
sc = nan(1, 2);
for k = 1:2, if any(valid(:,k)), sc(k) = mean(U(valid(:,k), k)); end, end
detail = struct('mode', 'joint', 'referenceEnergy', A, 'filteredEnergy', B, ...
    'patchScores', scores, 'valid', valid, 'validCounts', sum(valid,1), 'scaleScores', sc);
end

function [u, detail] = TSQA_RLV(EI, EJ, p)
valid = EI > p.epsilonE;
old = max(0, min(1, (EI - EJ) ./ (EI + p.epsilonE)));
response = zeros(size(EI));
ratio = max(0, min(1, EJ(valid) ./ EI(valid)));
response(valid) = 1 - sqrt(ratio);

a = nan(1, size(EI, 2)); legacy = a;
for s = 1:numel(a)
    if any(valid(:,s))
        a(s)      = mean(response(valid(:,s), s));
        legacy(s) = mean(old(valid(:,s), s));
    end
end
ok = isfinite(a); u = NaN; rmsScore = NaN; varianceScore = NaN;
if any(ok)
    rmsScore      = sum(a(ok) .* p.weights(ok)) / sum(p.weights(ok));
    varianceScore = sum(legacy(ok) .* p.weights(ok)) / sum(p.weights(ok));
end
switch lower(char(p.rlvMode))
    case 'rms',      u = rmsScore;      scaleScores = a;
    case 'variance', u = varianceScore; scaleScores = legacy;
    otherwise, error('rlvMode must be rms, variance or joint.');
end
detail = struct('mode', p.rlvMode, 'scaleScores', scaleScores, 'validCounts', sum(valid,1), ...
    'referenceEnergy', EI, 'filteredEnergy', EJ, 'rmsScore', rmsScore, 'varianceScore', varianceScore);
end

function [v, detail, A, B] = Strupatch(D, p)
g0 = D.g0; g = D.g; selection = D.structureSelection;
A = D.referenceEdgeData; B = D.filteredEdgeData;
switch lower(char(p.srMode))
    case 'guided'
        [v, detail] = guidedSR(g0, g, A.mask, selection.patchMask, p);
    case 'jaccard'
        den = nnz(A.mask | B.mask); v = NaN;
        if nnz(A.mask) > 0 && den > 0, v = nnz(A.mask & B.mask) / den; end
        detail = struct('referenceEdges', nnz(A.mask), 'filteredEdges', nnz(B.mask));
    case 'soft'
        [v, detail] = softSR(A.mask, B.mask, p);
    case 'tolerance'
        [v, detail] = TSQA_SR(A, B, p);
    otherwise
        error('srMode must be guided, soft, tolerance or jaccard.');
end
detail.referenceStructure = selection.structureImage;
detail.filteredStructure  = D.filteredStructure;
detail.patchMask          = selection.patchMask;
end

function [v, detail] = TSQA_SR(A, B, p)
na = nnz(A.mask); nb = nnz(B.mask); R = NaN; P = NaN; v = NaN;
if na > 0
    if nb == 0
        R = 0; P = 0; v = 0;
    else
        R = direction(A, B, p);
        P = direction(B, A, p);
        v = 0; if R + P > 0, v = 2 * R * P / (R + P); end
    end
end
detail = struct('recall', R, 'precision', P, 'referenceEdges', na, 'filteredEdges', nb);
end

function s = direction(A, B, p)
[H, W] = size(A.mask);
[y, x] = find(A.mask);
ix = sub2ind([H W], y, x);
best = zeros(size(y));
r = ceil(p.delta);
for dy = -r:r
    for dx = -r:r
        if dx^2 + dy^2 > p.delta^2, continue; end
        yy = y + dy; xx = x + dx;
        k = find(yy >= 1 & yy <= H & xx >= 1 & xx <= W);
        j = sub2ind([H W], yy(k), xx(k));
        keep = B.mask(j); k = k(keep); j = j(keep);
        a = A.mag(ix(k)); b = B.mag(j);
        ratio = zeros(size(a)); ok = max(a, b) > 0;
        ratio(ok) = min(a(ok), b(ok)) ./ max(a(ok), b(ok));
        dt = acos(min(1, abs(cos(A.theta(ix(k)) - B.theta(j)))));
        v = exp(-(dx^2 + dy^2) / (2 * p.delta^2) - dt.^2 / (2 * p.sigmaTheta^2)) .* ratio;
        best(k) = max(best(k), v);
    end
end
s = mean(best);
end

function [v, d] = guidedSR(g0, g, anchors, grid, p)
[x0, y0] = imgradientxy(g0, 'sobel'); [x1, y1] = imgradientxy(g, 'sobel');
G0 = hypot(x0, y0); G1 = hypot(x1, y1); [H, W] = size(g0);
roi = imdilate(anchors, strel('disk', ceil(p.delta), 0)) & grid;
ref = roi & (G0 >= imdilate(G0, strel('square', 3))) & G0 > p.textureMinFeature;
[y, x] = find(ref); ix = sub2ind([H W], y, x); a = G0(ix); best = zeros(size(a));
rr = ceil(p.delta); C = p.textureMinFeature^2;
for dy = -rr:rr
    for dx = -rr:rr
        if dx^2 + dy^2 > p.delta^2, continue; end
        yy = y + dy; xx = x + dx;
        k = find(yy >= 1 & yy <= H & xx >= 1 & xx <= W);
        j = sub2ind([H W], yy(k), xx(k));
        inside = grid(j); k = k(inside); j = j(inside);
        b = G1(j); aa = a(k);
        mag = (2 * aa .* b + C) ./ (aa.^2 + b.^2 + C);
        orient = min(1, abs(x0(ix(k)).*x1(j) + y0(ix(k)).*y1(j)) ./ max(aa.*b, eps));
        spatial = exp(-(dx^2 + dy^2) / (2 * p.delta^2));
        best(k) = max(best(k), mag .* orient * spatial);
    end
end
v = NaN; if ~isempty(a), v = sum(a .* best) / sum(a); end
match = zeros(H, W); match(ix) = best;
d = struct('mode', 'guided', 'evaluationReferenceMask', ref, 'referenceMatch', match, ...
    'referenceGradient', G0, 'filteredGradient', G1, 'referenceEdges', nnz(ref), 'recall', v);
end

function [v, detail] = softSR(A, B, p)
na = nnz(A); nb = nnz(B); v = NaN; R = NaN; P = NaN;
if na > 0
    if nb == 0
        R = 0; P = 0; v = 0;
    else
        dB = bwdist(B); dA = bwdist(A);
        a = double(dB(A)); b = double(dA(B));
        wa = exp(-max(a - p.srFreeShift, 0).^2 / (2 * p.srDistanceScale^2));
        wb = exp(-max(b - p.srFreeShift, 0).^2 / (2 * p.srDistanceScale^2));
        wa(a > p.srMaxShift) = 0; wb(b > p.srMaxShift) = 0;
        R = mean(wa); P = mean(wb);
        v = 0; if R + P > 0, v = 2 * R * P / (R + P); end
    end
end
detail = struct('recall', R, 'precision', P, 'referenceEdges', na, 'filteredEdges', nb);
end
