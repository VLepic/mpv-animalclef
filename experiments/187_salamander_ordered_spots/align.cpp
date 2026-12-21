#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using Spot=std::array<float,15>;
using Summary=std::array<float,8>;
struct Match {int a,b; float value;};

template<class T>
std::vector<T> load(const std::string& path) {
    std::ifstream input(path,std::ios::binary|std::ios::ate);
    if(!input) throw std::runtime_error(path);
    auto bytes=input.tellg();
    std::vector<T> data(static_cast<size_t>(bytes)/sizeof(T));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(data.data()),bytes);
    if(!input) throw std::runtime_error(path);
    return data;
}

Summary align(const Spot *a,int n,const Spot *b,int m,std::vector<Match>* trace=nullptr) {
    Summary best{};
    if(!n || !m) return best;
    int stride=m+1;
    std::vector<float> appearance(n*m), values(n*m), dp((n+1)*stride);
    std::vector<uint8_t> path((n+1)*stride);
    std::vector<Match> matches;
    for(int reverse=0; reverse<2; ++reverse) {
        for(int i=0;i<n;++i) for(int j=0;j<m;++j) {
            const Spot& r=a[i]; const Spot& c=b[reverse?m-1-j:j];
            float dx=r[1]-(reverse?1-c[1]:c[1]);
            float shape=0;
            for(int k=0;k<9;++k) shape+=std::abs(r[6+k]-c[6+(reverse?8-k:k)])/9;
            float cost=.5f*std::pow(dx/.22f,2)+.32f*std::abs(r[2]-c[2])
                +.18f*std::abs(r[3]-c[3])+.18f*std::abs(r[4]-c[4])
                +.28f*std::abs(r[5]-c[5])+1.1f*shape;
            appearance[i*m+j]=std::exp(-cost);
        }
        for(float shift: {-.10f,-.05f,0.0f,.05f,.10f}) {
            for(int i=0;i<n;++i) for(int j=0;j<m;++j) {
                float cy=b[reverse?m-1-j:j][0];
                float dy=a[i][0]-(reverse?1-cy:cy)-shift;
                float s=std::abs(dy)>.18f?0:appearance[i*m+j]*std::exp(-.5f*dy*dy/(.075f*.075f));
                values[i*m+j]=s;
                int k=(i+1)*stride+j+1;
                dp[k]=dp[k-stride];
                path[k]=1;
                if(dp[k-1]>dp[k]) {dp[k]=dp[k-1]; path[k]=2;}
                float hit=dp[k-stride-1]+(s-.28f)/.72f;
                if(s>.28f && hit>dp[k]) {dp[k]=hit; path[k]=3;}
            }
            float alignment=dp[n*stride+m];
            if(alignment<=best[0]) continue;
            matches.clear();
            int i=n,j=m,hits=0,distinct=0,bands=0;
            float sum=0,lo=1,hi=0;
            while(i && j) {
                int k=i*stride+j;
                if(path[k]==1) --i;
                else if(path[k]==2) --j;
                else {
                    --i;--j;
                    auto s=values[i*m+j];
                    int original=reverse?m-1-j:j;
                    matches.push_back({i,original,s});
                    if(s<.50f) continue;
                    ++hits; sum+=s;
                    float cy=a[i][0]; lo=std::min(lo,cy); hi=std::max(hi,cy);
                    bands|=1<<std::min(3,static_cast<int>(cy*4));
                    float alternative=0;
                    for(int t=0;t<m;++t) if(t!=j) alternative=std::max(alternative,values[i*m+t]);
                    for(int t=0;t<n;++t) if(t!=i) alternative=std::max(alternative,values[t*m+j]);
                    distinct+=(s-alternative>=.08f);
                }
            }
            best={alignment,alignment/std::sqrt(float(n*m)),float(hits),float(hits)/std::min(n,m),
                  std::max(0.f,hi-lo),float(__builtin_popcount(static_cast<unsigned>(bands))),float(distinct),hits?sum/hits:0.f};
            if(trace) *trace=matches;
        }
    }
    return best;
}

int main(int argc,char** argv) {
    if(argc!=3 && argc!=4) return 2;
    int n=std::stoi(argv[1]); std::string dir=argv[2];
    auto offsets=load<int32_t>(dir+"/offsets");
    auto spots=load<Spot>(dir+"/spots");
    if(offsets.size()!=size_t(n+1) || offsets.back()!=static_cast<int>(spots.size())) return 3;
    for(auto &s:spots) for(int j=2;j<=4;++j) s[j]=std::log(s[j]);
    if(argc==4) {
        std::ifstream pairs(argv[3]);
        std::ofstream out(dir+"/correspondences");
        int a,b;
        while(pairs>>a>>b) {
            std::vector<Match> chosen;
            auto result=align(spots.data()+offsets[a],offsets[a+1]-offsets[a],spots.data()+offsets[b],offsets[b+1]-offsets[b],&chosen);
            for(auto e:chosen) out<<a<<' '<<b<<' '<<e.a<<' '<<e.b<<' '<<e.value<<' '<<result[0]<<'\n';
        }
        return 0;
    }
    std::vector<Summary> result(size_t(n)*(n-1)/2);
    #pragma omp parallel for schedule(dynamic,3)
    for(int i=0;i<n;++i) {
        size_t k=size_t(i)*(2*n-i-1)/2;
        for(int j=i+1;j<n;++j)
            result[k+j-i-1]=align(spots.data()+offsets[i],offsets[i+1]-offsets[i],
                                  spots.data()+offsets[j],offsets[j+1]-offsets[j]);
    }
    std::ofstream out(dir+"/results",std::ios::binary);
    out.write(reinterpret_cast<char*>(result.data()),result.size()*sizeof(Summary));
    return out?0:4;
}
