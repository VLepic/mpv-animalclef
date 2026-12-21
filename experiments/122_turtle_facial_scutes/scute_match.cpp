// Verify a three-region similarity transform on independent facial-scale regions.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
constexpr int dimensions = 5, outputs = 6, max_seeds = 24;
using Record = std::array<float, outputs>;

struct Seed { float cost; int left, right; };
struct Transform { float a,b,x,y; };

bool estimate(const float* p, const float* q, const int* l, const int* r, Transform& h) {
    float x=0, y=0, u=0, v=0;
    for (int k=0;k<3;++k) {
        x+=p[dimensions*l[k]]/3; y+=p[dimensions*l[k]+1]/3;
        u+=q[dimensions*r[k]]/3; v+=q[dimensions*r[k]+1]/3;
    }
    float dot=0, cross=0, norm=0;
    for (int k=0;k<3;++k) {
        const float dx=p[dimensions*l[k]]-x, dy=p[dimensions*l[k]+1]-y;
        const float du=q[dimensions*r[k]]-u, dv=q[dimensions*r[k]+1]-v;
        dot+=dx*du+dy*dv; cross+=dx*dv-dy*du; norm+=dx*dx+dy*dy;
    }
    if (norm<1e-5f) return false;
    h.a=dot/norm; h.b=cross/norm;
    h.x=u-h.a*x+h.b*y; h.y=v-h.b*x-h.a*y;
    const float scale2=h.a*h.a+h.b*h.b;
    return scale2>.16f && scale2<6.25f;
}

Record verify(const float* p, const float* q, int n, int m, const int* l, const int* r, const Transform& h) {
    const float scale2=h.a*h.a+h.b*h.b, log_scale2=std::log(scale2);
    std::vector<int> best(n,-1), reverse(m,-1);
    std::vector<float> err(n,1.f), rev_err(m,1.f);
    for (int i=0;i<n;++i) {
        if (i==l[0] || i==l[1] || i==l[2]) continue;
        const auto src=p+dimensions*i;
        const float x=h.a*src[0]-h.b*src[1]+h.x, y=h.b*src[0]+h.a*src[1]+h.y;
        for (int j=0;j<m;++j) {
            if (j==r[0] || j==r[1] || j==r[2]) continue;
            const auto dst=q+dimensions*j;
            const float dx=x-dst[0], dy=y-dst[1], d2=dx*dx+dy*dy;
            if (d2>.0064f || std::abs(src[3]-dst[3])>.45f ||
                std::abs(src[2]+log_scale2-dst[2])>.85f) continue;
            const float radius=std::min(.08f,.021f*std::sqrt(std::sqrt(scale2))+.28f*std::exp(.5f*dst[2]));
            const float cost=d2/(radius*radius);
            if (cost<err[i]) { err[i]=cost; best[i]=j; }
            if (cost<rev_err[j]) { rev_err[j]=cost; reverse[j]=i; }
        }
    }
    float count=0, distance=0, sizes=0, shape=0, sx=0, sy=0, square=0;
    for (int i=0;i<n;++i) {
        const int j=best[i];
        if (j<0 || reverse[j]!=i) continue;
        const auto src=p+dimensions*i, dst=q+dimensions*j;
        ++count; distance+=std::sqrt(err[i]); sizes+=std::abs(src[2]+log_scale2-dst[2]);
        shape+=std::abs(src[3]-dst[3]); sx+=src[0]; sy+=src[1]; square+=src[0]*src[0]+src[1]*src[1];
    }
    if (count==0) return {};
    const float variance=std::max(0.f,square/count-(sx*sx+sy*sy)/(count*count));
    return {count,count/(std::min(n,m)-3),std::sqrt(variance)*std::min(1.f,std::sqrt(scale2)),
            1-distance/count,1-sizes/(count*.85f),1-shape/(count*.45f)};
}

Record match(const float* p,const float* q,int n,int m,const int* lt,const int* rt,
             const float* ls,const float* rs,int nl,int nr) {
    if (std::min(n,m)<5 || nl==0 || nr==0) return {};
    std::vector<Seed> seeds;
    for (int i=0;i<nl;++i) for (int j=0;j<nr;++j) {
        const auto a=ls+4*i, b=rs+4*j;
        if (a[2]!=b[2] || std::abs(a[3]-b[3])>.91f) continue;
        const float d=std::abs(a[0]-b[0])+std::abs(a[1]-b[1]);
        if (d>.19f) continue;
        float delta=0, shape=0;
        for (int k=0;k<3;++k) {
            const auto u=p+dimensions*lt[3*i+k], v=q+dimensions*rt[3*j+k];
            delta+=std::abs((u[2]-v[2])-2*(a[3]-b[3]));
            shape+=std::abs(u[3]-v[3]);
        }
        if (delta>2.65f || shape>1.25f) continue;
        seeds.push_back({d+.06f*delta+.05f*shape,i,j});
    }
    const int limit=std::min(max_seeds,static_cast<int>(seeds.size()));
    std::partial_sort(seeds.begin(),seeds.begin()+limit,seeds.end(),[](auto one,auto two){
        if (one.cost!=two.cost) return one.cost<two.cost;
        if (one.left!=two.left) return one.left<two.left;
        return one.right<two.right;
    });
    Record top={}; float best_quality=0;
    for (int k=0;k<limit;++k) {
        const int* l=lt+3*seeds[k].left; const int* r=rt+3*seeds[k].right;
        Transform h;
        if (!estimate(p,q,l,r,h)) continue;
        auto candidate=verify(p,q,n,m,l,r,h);
        const float quality=candidate[0]+.25f*candidate[3]+.15f*candidate[4]+.10f*candidate[2];
        if (quality>best_quality) {top=candidate;best_quality=quality;}
    }
    return top;
}
}

extern "C" void match_pairs(int size,int width,int triangles,const int* pairs,const int* counts,
                            const float* points,const int* tri,const float* signatures,float* result) {
    #pragma omp parallel for schedule(dynamic,32)
    for (int k=0;k<size;++k) {
        const int i=pairs[2*k], j=pairs[2*k+1];
        const auto record=match(points+i*width*dimensions,points+j*width*dimensions,counts[2*i],counts[2*j],
                                tri+i*triangles*3,tri+j*triangles*3,signatures+i*triangles*4,signatures+j*triangles*4,
                                counts[2*i+1],counts[2*j+1]);
        std::copy(record.begin(),record.end(),result+k*outputs);
    }
}
