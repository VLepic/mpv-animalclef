#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr int N = 256;
constexpr std::array<int, 5> sx{0, 4, -4, 0, 0};
constexpr std::array<int, 5> sy{0, 0, 0, 4, -4};
constexpr std::array<int, 8> dx{3, 0, 3, 3, 7, 0, 7, 7};
constexpr std::array<int, 8> dy{0, 3, 3, -3, 0, 7, 7, -7};

float pixel(const unsigned char* img, float x, float y) {
    const int i = static_cast<int>(x), j = static_cast<int>(y);
    const float h=x-i, v=y-j;
    return (1-v)*((1-h)*img[j*N+i]+h*img[j*N+i+1])
           +v*((1-h)*img[(j+1)*N+i]+h*img[(j+1)*N+i+1]);
}
bool away(float x, float y, const float* points, int n) {
    for (int i=0; i<n; ++i) {
        const float u=x-points[2*i], v=y-points[2*i+1];
        if (u*u+v*v<15*15) return false;
    }
    return true;
}
bool inside(const unsigned char* safe, float x, float y, int margin) {
    return x>=margin && y>=margin && x<N-margin && y<N-margin &&
           safe[static_cast<int>(y+.5f)*N+static_cast<int>(x+.5f)]!=0;
}
}

// Compare contrasts along matching anatomical directions after applying the
// complete similarity transform. All five offsets use the same source sites.
extern "C" void evaluate(const unsigned char* from, const unsigned char* to,
                         const unsigned char* m1, const unsigned char* m2,
                         const float* matrix, const float* first, const float* second,
                         int n, float* out) {
    float x0=N, y0=N, x1=0, y1=0;
    for (int i=0; i<n; ++i) {
        x0=std::min(x0,first[2*i]); x1=std::max(x1,first[2*i]);
        y0=std::min(y0,first[2*i+1]); y1=std::max(y1,first[2*i+1]);
    }
    std::array<double,5> sum{};
    double mass = 0;
    int samples = 0, centres=0;
    for (int y=8; y<N-8; y+=3) for (int x=8; x<N-8; x+=3) {
        if (x<x0-28 || x>x1+28 || y<y0-28 || y>y1+28) continue;
        const float u=matrix[0]*x+matrix[1]*y+matrix[2];
        const float v=matrix[3]*x+matrix[4]*y+matrix[5];
        if (!inside(m1,x,y,8) || !inside(m2,u,v,6) ||
            !away(x,y,first,n) || !away(u,v,second,n)) continue;
        bool used=false;
        for (int k=0; k<8; ++k) {
            const int xx=x+dx[k], yy=y+dy[k];
            const float uu=u+matrix[0]*dx[k]+matrix[1]*dy[k];
            const float vv=v+matrix[3]*dx[k]+matrix[4]*dy[k];
            if (!inside(m1,xx,yy,7) || !inside(m2,uu,vv,6) ||
                !away(xx,yy,first,n) || !away(uu,vv,second,n)) continue;
            const float diff=from[yy*N+xx]-from[y*N+x];
            if (std::abs(diff)<3) continue;
            const int sign=diff>0?1:-1;
            const float weight=std::min(16.f,std::abs(diff));
            for (int s=0; s<5; ++s) {
                const float d=pixel(to,uu+sx[s],vv+sy[s])-pixel(to,u+sx[s],v+sy[s]);
                sum[s]+=weight*sign*std::clamp(d/3.f,-1.f,1.f);
            }
            mass+=weight; ++samples; used=true;
        }
        centres+=used;
    }
    out[0]=static_cast<float>(centres); out[1]=static_cast<float>(samples);
    out[2]=mass ? static_cast<float>(sum[0]/mass) : 0.f;
    out[3]=mass ? static_cast<float>((sum[0]-*std::max_element(sum.begin()+1,sum.end()))/mass) : 0.f;
}
