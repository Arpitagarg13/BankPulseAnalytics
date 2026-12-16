library(PortfolioAnalytics)
library(quantmod)
data <- read.csv("Portfolio Optimisation .csv",header=TRUE)
data_ts <- ts(data)
data_xts <- as.xts(data_ts)
str(data_xts)
data_port <- data_xts[,2:6]
str(data_port)
chart.CumReturns(data_port,main="Cumulative Returns",
                 legend.loc ="topleft",geometric = TRUE )
chart.Drawdown(data_port,legend.loc = "bottomleft")
downside_risk=data.frame(table.DownsideRisk(data_port,p=.95))
chart.Correlation(data_port,histogram = FALSE,method="pearson")
chart.Boxplot(data_port,sort.by = "variance")
des_stat=data.frame(table.Distributions(data_port))
my_portfolio <- portfolio.spec(colnames(data_port))
my_portfolio <- add.constraint(portfolio =my_portfolio,
                                 type = "full_investment") 
my_portfolio <- add.constraint(portfolio =my_portfolio,
                                 type = "long_only") 

my_portfolio <- add.objective(portfolio =my_portfolio,
                                 type = "return",name = "mean")
my_portfolio<- add.objective(portfolio =my_portfolio,
                                type = "risk",name = "StdDev")
print(my_portfolio)

opt <- optimize.portfolio(data_port,portfolio = my_portfolio,
                          optimize_method ="random",trace=TRUE) 
chart.RiskReward(opt,risk.col = "StdDev",return.col="mean",chart.assets =TRUE)
chart.Concentration(opt,risk.col = "StdDev",return.col="mean",
                    chart.assets =TRUE)
print(opt)
extractWeights(opt)
chart.Weights(opt)
chart.EF.Weights(opt,match.col="StdDev")
efficient_options <- create.EfficientFrontier(data_port, portfolio=my_portfolio,
                        n.portfolios = 20,match.col="mean",type ="random",search_size = 1500)
summary(efficient_options,digits=4)         
des_stat=data.frame(table.Distributions(data_port))  

