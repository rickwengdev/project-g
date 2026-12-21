// AP evaluated on all assignment changes, without a draw x event x bin array.
// Each model uses its own fixed 1000 score bins. The next change is paired.
#include <algorithm>
#include <cmath>
#include <vector>

struct Score {
    std::vector<int> count;
    std::vector<int> tp;
    int total = 0;
    int hits = 0;
    double area = 0;
    explicit Score(int n) : count(n,0), tp(n,0) {}
    void add(int i,int dc,int dt) {
        count[i]+=dc;
        tp[i]+=dt;
        total+=dc;
        hits+=dt;
    }
    void integrate() {
        double best=0, result=0;
        int n=total, h=hits;
        for(int b=int(tp.size())-1; b>=0 && h; --b) {
            // A bin with no TP cannot improve the precision envelope
            // of any earlier TP. Empty bins obey the same property.
            if (tp[b]>0) {
                best=std::max(best, static_cast<double>(h)/std::max(n,1));
                result+=tp[b]*best;
            }
            h-=tp[b];
            n-=count[b];
        }
        area=result;
    }
};

extern "C" int bootstrap(
    int events, int bins, int states, int draws, int probes,
    const int* base, const int* weights, const int* positive,
    const int* ptr, const int* changes, const int* requested,
    const double* distance, double* nominal, double* stats) {
    for(int i=0; i<draws; ++i) {
        const int* w=weights+events*i;
        double* out=stats+(probes+4)*i;
        Score data[2]={Score(bins),Score(bins)};
        int denominator=0;
        for(int j=0; j<events; ++j) {
            if (!w[j]) continue;
            denominator+=w[j]*positive[j];
            for(int a=0; a<2; ++a) {
                const int* src=base+2*bins*(events*a+j);
                for(int b=0;b<bins;++b)
                    data[a].add(b,w[j]*src[2*b],w[j]*src[2*b+1]);
            }
        }
        if (denominator<=0) return 1;
        double maximum=0., lo=101., hi=-101., radius=2.;
        int next=0;
        for(int j=0;j<states;++j) {
            int active=j==0?3:0;
            for(int v=ptr[j];v<ptr[j+1];++v) {
                const int* u=changes+5*v;
                const int c=w[u[1]];
                if(c) {
                    data[u[0]].add(u[2],u[3]*c,u[4]*c);
                    active|=1<<u[0];
                }
            }
            if(active&1) data[0].integrate();
            if(active&2) data[1].integrate();
            const double delta=100.*(data[1].area-data[0].area)/denominator;
            if(i==0) nominal[j]=delta;
            maximum=std::max(maximum,std::abs(delta-nominal[j]));
            lo=std::min(lo,delta);
            hi=std::max(hi,delta);
            if(delta<=1.e-10) radius=std::min(radius,distance[j]);
            while(next<probes && requested[next]==j) {
                out[4+next]=delta;
                ++next;
            }
        }
        if (next!=probes) return 2;
        out[0]=maximum; out[1]=lo; out[2]=hi; out[3]=radius;
    }
    return 0;
}
