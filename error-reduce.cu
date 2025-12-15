template<unsigned int TILE_SIZE>
__global__ void reduce_optimized(const float* d_in, float* d_out, int n) {
    __shared__ float smem[TILE_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int start = bid * blockDim.x;
    unsigned int end = (bid+1) * blockDim.x;

    float sum = 0.0f;
    for(int k=start; k<end&&k<n; k+=TILE_SIZE){
        sum += d_in[k+tid];
    }
    smem[tid] = sum;//注意，我启动kernel时tile_size为32,block_size为256;所以会出错。下面是我想修改的。
    smem[tid%TILE_SIZE] = sum;//但是还是出错了，会被覆盖掉。所以进一步修改，如下一行
    smem[tid%TILE_SIZE] += sum;//其实还是错的
    __syncthreads();

    for (unsigned int s = TILE_SIZE / 2; s > 0; s >>= 1) {
        if (tid + s < TILE_SIZE) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_out[bid] = smem[0];
    }
}