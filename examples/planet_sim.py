"""Grid climate simulation: latitude bands, seasons, water cycle, ice."""
import math
def simulate(days=3650, bands=18):
    temp=[15-0.6*abs(i-bands//2)*2 for i in range(bands)]
    water=[50.0]*bands; ice=[0.0]*bands
    for day in range(days):
        season=math.sin(2*math.pi*day/365)
        for i in range(bands):
            lat=(i-bands/2)/(bands/2)
            solar=30*(1-abs(lat)) + 10*season*(1 if lat>0 else -1)
            temp[i]+= (solar-temp[i])*0.05
            if temp[i]<0:
                ice[i]=min(water[i],ice[i]+0.1); water[i]-=0.1
            elif ice[i]>0:
                melt=min(ice[i],0.1); ice[i]-=melt; water[i]+=melt
            # diffusion to neighbours
            if i>0:
                d=(temp[i-1]-temp[i])*0.01; temp[i]+=d; temp[i-1]-=d
    return temp,water,ice

if __name__=="__main__":
    t,w,ice=simulate()
    for i in range(len(t)):
        print(i, round(t[i],1), round(w[i],1), round(ice[i],1))
